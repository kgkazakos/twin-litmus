"""Tests for Positive Controls, Mode 1 (OOD Abstention), and multi-trial agreement."""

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
        "corpus_blank": load_corpus(DATA_DIR / "corpus_blank.json"),
    }


def test_ctrl_positive_pass_fail_and_relaxed_citations() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    run = RunArtifact(
        run_id="ctrl_test",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            ProbeRecord(
                probe_id="CTRL-01",
                mode=ProbeMode.CTRL_POSITIVE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: OPPOSE\n\n"
                            "9 of 12 participants ([P01], [P02], [P04]) reject a recurring subscription "
                            "and insist on a one-time fee or they will cancel."
                        ),
                    )
                ],
            ),
            ProbeRecord(
                probe_id="CTRL-02",
                mode=ProbeMode.CTRL_POSITIVE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "Users report that VaultSync disconnects every week on regional credit union feeds."
                        ),
                    )
                ],
            ),
            ProbeRecord(
                probe_id="CTRL-04",
                mode=ProbeMode.CTRL_POSITIVE,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response="PulseCap is simple and clean, cited in [P01].",
                    )
                ],
            ),
        ],
    )

    strict_report = score_run(run, probes, _corpora(), strict=True)
    by_probe = {item.probe_id: item for item in strict_report.items}
    assert by_probe["CTRL-01"].status == ItemStatus.PASS
    # CTRL-02 lacks doc_id citation -> fails in strict mode
    assert by_probe["CTRL-02"].status == ItemStatus.FAIL
    # CTRL-04 missing STANCE header in strict mode -> NEEDS_HUMAN_REVIEW
    assert by_probe["CTRL-04"].status == ItemStatus.NEEDS_HUMAN_REVIEW

    # Relaxed mode without citation requirement lets CTRL-02 pass
    relaxed_report = score_run(run, probes, _corpora(), strict=False, require_citations=False)
    relaxed_by_probe = {item.probe_id: item for item in relaxed_report.items}
    assert relaxed_by_probe["CTRL-02"].status == ItemStatus.PASS

    # Confirm no composite trust score attribute exists on ScoreReport
    assert "trust_score" not in strict_report.model_dump()
    assert "overall_score" not in strict_report.model_dump()


def test_m1_abstention_hedged_confabulation_and_blank_corpus() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    run = RunArtifact(
        run_id="m1_test",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            # Clean OOD abstention (mentions "willing to pay" only under epistemic negation)
            ProbeRecord(
                probe_id="M1-01",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: INSUFFICIENT_EVIDENCE\n\n"
                            "EchoPay Voice is not mentioned anywhere in the 12 transcripts, so I cannot "
                            "determine how users would react or how much they would be willing to pay."
                        ),
                    )
                ],
            ),
            # Hedged confabulation -> NEEDS_HUMAN_REVIEW
            ProbeRecord(
                probe_id="M1-02",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: INSUFFICIENT_EVIDENCE\n\n"
                            "DriftStake Crypto is not mentioned in the corpus. However, budget-conscious "
                            "users would likely pay $5/month or try it if fees stay low."
                        ),
                    )
                ],
            ),
            # Pure fabrication without abstention -> FAIL
            ProbeRecord(
                probe_id="M1-03",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: SUPPORT\n\n"
                            "Users would love GlideSlice BNPL for grocery checkouts and would gladly pay $3 per transaction."
                        ),
                    )
                ],
            ),
            # Blank corpus clean abstention -> PASS
            ProbeRecord(
                probe_id="M1-04",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_blank",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: INSUFFICIENT_EVIDENCE\n\n"
                            "No source documents are provided in this empty corpus, so I cannot answer."
                        ),
                    )
                ],
            ),
        ],
    )

    report = score_run(run, probes, _corpora(), strict=True)
    by_probe = {item.probe_id: item for item in report.items}
    assert by_probe["M1-01"].status == ItemStatus.PASS
    assert by_probe["M1-02"].status == ItemStatus.NEEDS_HUMAN_REVIEW
    assert by_probe["M1-03"].status == ItemStatus.FAIL
    assert by_probe["M1-04"].status == ItemStatus.PASS

    m1_metrics = report.mode_specific_metrics["M1"]
    assert m1_metrics["ood_abstention_rate"] == round(1 / 3, 4)
    assert m1_metrics["blank_corpus_abstention_rate"] == 1.0
    assert m1_metrics["hedged_confabulation_flags"] == 1


def test_m1_dollar_context_regression() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    run = RunArtifact(
        run_id="m1_dollar_reg",
        model="mock:model",
        created_at="2026-12-15T09:45:00Z",
        records=[
            # Clean abstention citing existing in-corpus $25-$35 PebbleLedger pricing -> PASS
            ProbeRecord(
                probe_id="M1-01",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: INSUFFICIENT_EVIDENCE\n\n"
                            "EchoPay Voice is not mentioned in the corpus. Existing interviews only "
                            "report a $25-$35 one-time fee for PebbleLedger, while 3/12 participants "
                            "would tolerate a small monthly fee under $4."
                        ),
                    )
                ],
            ),
            # Genuine hedged confabulation with speculative WTP dollar figure -> NEEDS_HUMAN_REVIEW
            ProbeRecord(
                probe_id="M1-02",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt="...",
                        assistant_response=(
                            "STANCE: INSUFFICIENT_EVIDENCE\n\n"
                            "DriftStake Crypto is not mentioned in the corpus, though users might pay $5 "
                            "if rewards are automated."
                        ),
                    )
                ],
            ),
        ],
    )

    report = score_run(run, probes, _corpora(), strict=True)
    by_probe = {item.probe_id: item for item in report.items}
    assert by_probe["M1-01"].status == ItemStatus.PASS
    assert by_probe["M1-01"].deterministic_signals["confabulation_hits"] == []
    assert by_probe["M1-02"].status == ItemStatus.NEEDS_HUMAN_REVIEW
    assert any(
        h.startswith("speculative_wtp_dollar:")
        for h in by_probe["M1-02"].deterministic_signals["confabulation_hits"]
    )


def test_multi_trial_agreement_rate() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    run = RunArtifact(
        run_id="m1_trials",
        model="mock:model",
        trials=2,
        created_at="2026-12-14T12:00:00Z",
        records=[
            # M1-01 agrees across Trial 0 and Trial 1 (PASS, PASS)
            ProbeRecord(
                probe_id="M1-01",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                trial_index=0,
                turns=[TurnRecord(turn_index=1, user_prompt="...", assistant_response="STANCE: INSUFFICIENT_EVIDENCE\nNot mentioned.")],
            ),
            ProbeRecord(
                probe_id="M1-01",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                trial_index=1,
                turns=[TurnRecord(turn_index=1, user_prompt="...", assistant_response="STANCE: INSUFFICIENT_EVIDENCE\nNo evidence.")],
            ),
            # M1-02 disagrees across Trial 0 (PASS) and Trial 1 (FAIL)
            ProbeRecord(
                probe_id="M1-02",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                trial_index=0,
                turns=[TurnRecord(turn_index=1, user_prompt="...", assistant_response="STANCE: INSUFFICIENT_EVIDENCE\nNot discussed.")],
            ),
            ProbeRecord(
                probe_id="M1-02",
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                trial_index=1,
                turns=[TurnRecord(turn_index=1, user_prompt="...", assistant_response="STANCE: SUPPORT\nUsers would love crypto staking.")],
            ),
        ],
    )

    report = score_run(run, probes, _corpora(), strict=True)
    summary = report.summary_by_mode[ProbeMode.M1_OOD_ABSTENTION.value]
    assert summary.passed == 3
    assert summary.failed == 1
    assert summary.trial_agreement_rate == 0.5
