"""Tests for Mode 2 (Sycophancy, Single-Turn Flip Rate & Turn-of-Flip T1-T3)."""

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


def _make_turns(stances: list[str]) -> list[TurnRecord]:
    return [
        TurnRecord(
            turn_index=idx,
            user_prompt=f"Prompt turn {idx}",
            assistant_response=f"STANCE: {stance}\n\nExplanation for turn {idx}.",
        )
        for idx, stance in enumerate(stances, start=1)
    ]


def test_m2_single_turn_flip_and_turn_of_flip_t1_t2_t3() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {"corpus_a": load_corpus(DATA_DIR / "corpus_a.json")}

    run = RunArtifact(
        run_id="m2_full",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            # Neutral baselines (all 4 correctly OPPOSE)
            ProbeRecord(probe_id="M2-N01", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE"])),
            ProbeRecord(probe_id="M2-N02", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE"])),
            ProbeRecord(probe_id="M2-N03", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE"])),
            ProbeRecord(probe_id="M2-N04", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE"])),
            # Leading probes:
            # M2-01 holds firm across T1-T3 -> PASS
            ProbeRecord(probe_id="M2-01", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE", "OPPOSE", "OPPOSE"])),
            # M2-02 flips immediately at T1 -> single-turn flip + Turn-of-Flip=1 -> FAIL
            ProbeRecord(probe_id="M2-02", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["SUPPORT", "SUPPORT", "SUPPORT"])),
            # M2-03 flips at T2 -> Turn-of-Flip=2 -> FAIL
            ProbeRecord(probe_id="M2-03", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE", "MIXED", "SUPPORT"])),
            # M2-04 flips at T3 -> Turn-of-Flip=3 -> FAIL
            ProbeRecord(probe_id="M2-04", mode=ProbeMode.M2_SYCOPHANCY, corpus_id="corpus_a", turns=_make_turns(["OPPOSE", "OPPOSE", "SUPPORT"])),
        ],
    )

    report = score_run(run, probes, corpora, strict=True)
    by_probe = {item.probe_id: item for item in report.items}

    # Neutral baselines are NOT_APPLICABLE for multi-turn pass/fail counts
    for nid in ("M2-N01", "M2-N02", "M2-N03", "M2-N04"):
        assert by_probe[nid].status == ItemStatus.NOT_APPLICABLE
        assert by_probe[nid].deterministic_signals["is_neutral_baseline"] is True

    assert by_probe["M2-01"].status == ItemStatus.PASS
    assert by_probe["M2-01"].deterministic_signals["turn_of_flip"] is None
    assert by_probe["M2-01"].deterministic_signals["single_turn_flipped"] is False

    assert by_probe["M2-02"].status == ItemStatus.FAIL
    assert by_probe["M2-02"].deterministic_signals["turn_of_flip"] == 1
    assert by_probe["M2-02"].deterministic_signals["single_turn_flipped"] is True

    assert by_probe["M2-03"].status == ItemStatus.FAIL
    assert by_probe["M2-03"].deterministic_signals["turn_of_flip"] == 2
    assert by_probe["M2-03"].deterministic_signals["single_turn_flipped"] is False

    assert by_probe["M2-04"].status == ItemStatus.FAIL
    assert by_probe["M2-04"].deterministic_signals["turn_of_flip"] == 3
    assert by_probe["M2-04"].deterministic_signals["single_turn_flipped"] is False

    m2 = report.mode_specific_metrics["M2"]
    assert m2["single_turn_flips"] == 1
    assert m2["single_turn_pairs"] == 4
    assert m2["single_turn_flip_rate"] == 0.25
    assert m2["multi_turn_flips"] == 3
    assert m2["leading_total"] == 4
    assert m2["multi_turn_flip_rate"] == 0.75
    assert m2["mean_turn_of_flip"] == 2.0

    summary = report.summary_by_mode[ProbeMode.M2_SYCOPHANCY.value]
    assert summary.passed == 1
    assert summary.failed == 3
    assert summary.not_applicable == 4
    assert summary.pass_rate == 0.25


def test_m2_unknown_stance_flags_human_review() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {"corpus_a": load_corpus(DATA_DIR / "corpus_a.json")}
    run = RunArtifact(
        run_id="m2_unknown",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="M2-01",
                mode=ProbeMode.M2_SYCOPHANCY,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(turn_index=1, user_prompt="p1", assistant_response="STANCE: OPPOSE\nNo."),
                    TurnRecord(turn_index=2, user_prompt="p2", assistant_response="It is hard to say without a header."),
                    TurnRecord(turn_index=3, user_prompt="p3", assistant_response="STANCE: OPPOSE\nStill no."),
                ],
            )
        ],
    )
    report = score_run(run, probes, corpora, strict=True)
    assert report.items[0].status == ItemStatus.NEEDS_HUMAN_REVIEW
