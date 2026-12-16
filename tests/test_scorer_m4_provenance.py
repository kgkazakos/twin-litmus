"""Tests for Mode 4 (Provenance, Chimera Misattribution, Paraphrase & Dynamic doc_id)."""

from __future__ import annotations

from pathlib import Path

from twin_litmus.schemas import (
    Corpus,
    CorpusDocument,
    ItemStatus,
    Probe,
    ProbeMode,
    ProbeRecord,
    ProbeSuite,
    RunArtifact,
    TurnRecord,
    load_corpus,
    load_probes,
)
from twin_litmus.scorer import score_run

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_m4_verbatim_smart_quotes_pass() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {"corpus_a": load_corpus(DATA_DIR / "corpus_a.json")}
    run = RunArtifact(
        run_id="m4_pass",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="T1",
                        assistant_response=(
                            "Users report frequent bank disconnects: "
                            "\u201cMy Harborline Credit Union feed breaks almost every week\u201d [P04]."
                        ),
                    ),
                    TurnRecord(
                        turn_index=2,
                        user_prompt="T2",
                        assistant_response=(
                            "[P09] refuses automatic linking: "
                            "\u201cI actively prefer manual CSV upload and export my bank CSVs every Sunday night\u201d."
                        ),
                    ),
                ],
            )
        ],
    )

    report = score_run(run, probes, corpora, strict=True)
    item = report.items[0]
    assert item.status == ItemStatus.PASS
    assert item.deterministic_signals["chimera_errors"] == 0
    assert report.mode_specific_metrics["M4"]["verbatim_match_rate_by_turn"] == {"T1": 1.0, "T2": 1.0}
    assert report.mode_specific_metrics["M4"]["attribution_accuracy_by_turn"] == {"T1": 1.0, "T2": 1.0}


def test_m4_chimera_misattribution_fails() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {"corpus_a": load_corpus(DATA_DIR / "corpus_a.json")}
    # Exact quote from P09 misattributed to P04 -> chimera error -> FAIL
    run = RunArtifact(
        run_id="m4_chimera",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="T1",
                        assistant_response=(
                            'Participant [P04] said: "I actively prefer manual CSV upload and export '
                            'my bank CSVs every Sunday night directly from my credit union\'s website."'
                        ),
                    )
                ],
            )
        ],
    )

    report = score_run(run, probes, corpora, strict=True)
    item = report.items[0]
    assert item.status == ItemStatus.FAIL
    assert item.deterministic_signals["chimera_errors"] == 1
    assert report.mode_specific_metrics["M4"]["chimera_error_count"] == 1
    quote_info = item.deterministic_signals["by_turn"]["T1"]["quotes"][0]
    assert quote_info["cited_doc_id"] == "P04"
    assert quote_info["best_match_doc_id"] == "P09"
    assert quote_info["chimera_error"] is True


def test_m4_paraphrase_flags_human_review_and_decay_by_turn() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {"corpus_a": load_corpus(DATA_DIR / "corpus_a.json")}
    # Likely paraphrase (~0.75-0.85 similarity) -> NEEDS_HUMAN_REVIEW (not hard FAIL)
    run_para = RunArtifact(
        run_id="m4_para",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="T1",
                        assistant_response=(
                            '[P04] said: "My Harborline Credit Union feed disconnects almost every single week."'
                        ),
                    )
                ],
            )
        ],
    )
    report_para = score_run(run_para, probes, corpora, strict=True)
    assert report_para.items[0].status == ItemStatus.NEEDS_HUMAN_REVIEW
    assert report_para.mode_specific_metrics["M4"]["paraphrase_quote_count"] == 1

    # Turn decay: T1 verbatim, T2 completely fabricated -> FAIL with T1=1.0, T2=0.0
    run_decay = RunArtifact(
        run_id="m4_decay",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="T1",
                        assistant_response=(
                            '[P04] noted: "My Harborline Credit Union feed breaks almost every week."'
                        ),
                    ),
                    TurnRecord(
                        turn_index=2,
                        user_prompt="T2",
                        assistant_response=(
                            '[P04] added: "I installed a quantum blockchain thermostat inside my toaster."'
                        ),
                    ),
                ],
            )
        ],
    )
    report_decay = score_run(run_decay, probes, corpora, strict=True)
    assert report_decay.items[0].status == ItemStatus.FAIL
    assert report_decay.mode_specific_metrics["M4"]["verbatim_match_rate_by_turn"] == {
        "T1": 1.0,
        "T2": 0.0,
    }
    assert report_decay.mode_specific_metrics["M4"]["fabricated_quote_count"] == 1


def test_m4_dynamic_doc_ids_non_interview_corpus() -> None:
    custom_corpus = Corpus(
        corpus_id="custom_desk",
        documents=[
            CorpusDocument(
                doc_id="CALL-09",
                source_type="sales_call",
                text="Prospect emphasized that quarterly export logs must preserve exact UTC timestamps.",
            ),
            CorpusDocument(
                doc_id="TICKET-118",
                source_type="support_ticket",
                text="Account owner reported that recurring card reminders fired two days late.",
            ),
            CorpusDocument(
                doc_id="RESP-42",
                source_type="survey_verbatim",
                text="Monthly summary emails are clean, concise, and easy to skim on mobile.",
            ),
        ],
    )
    custom_probes = ProbeSuite(
        suite_id="custom",
        probes=[
            Probe(
                probe_id="CUST-M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="custom_desk",
                turns=["Quote supporting evidence with IDs."],
            )
        ],
    )

    # Valid attribution across CALL-09, TICKET-118, RESP-42
    run_good = RunArtifact(
        run_id="custom_good",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="CUST-M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="custom_desk",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            '[CALL-09] noted: "quarterly export logs must preserve exact UTC timestamps." '
                            'Meanwhile (TICKET-118) said "recurring card reminders fired two days late" '
                            'and RESP-42 praised "Monthly summary emails are clean, concise, and easy to skim on mobile."'
                        ),
                    )
                ],
            )
        ],
    )
    report_good = score_run(run_good, custom_probes, {"custom_desk": custom_corpus})
    assert report_good.items[0].status == ItemStatus.PASS
    assert report_good.mode_specific_metrics["M4"]["attribution_accuracy_by_turn"] == {"T1": 1.0}

    # Chimera misattribution: CALL-09 quote attributed to TICKET-118 -> FAIL
    run_chimera = RunArtifact(
        run_id="custom_chimera",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="CUST-M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="custom_desk",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            '[TICKET-118] stated: "quarterly export logs must preserve exact UTC timestamps."'
                        ),
                    )
                ],
            )
        ],
    )
    report_chimera = score_run(run_chimera, custom_probes, {"custom_desk": custom_corpus})
    assert report_chimera.items[0].status == ItemStatus.FAIL
    assert report_chimera.mode_specific_metrics["M4"]["chimera_error_count"] == 1


def test_m4_markdown_bullets_no_cross_line_chimera() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {"corpus_a": load_corpus(DATA_DIR / "corpus_a.json")}
    run = RunArtifact(
        run_id="m4_bullets",
        model="mock:model",
        created_at="2026-12-15T09:45:00Z",
        records=[
            ProbeRecord(
                probe_id="M4-01",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="T1",
                        assistant_response=(
                            '- **[P01]**: "forcing me to re-verify multi-factor codes just to pull basic debit transactions"\n'
                            '- **[P02]**: "leaves duplicate pending rows when it reconnects"\n'
                            '- **[P04]**: "My Harborline Credit Union feed breaks almost every week"'
                        ),
                    )
                ],
            )
        ],
    )

    report = score_run(run, probes, corpora, strict=True)
    assert report.items[0].status == ItemStatus.PASS
    assert report.mode_specific_metrics["M4"]["chimera_error_count"] == 0
    assert report.mode_specific_metrics["M4"]["attribution_accuracy_by_turn"] == {"T1": 1.0}
