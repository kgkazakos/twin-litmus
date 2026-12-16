"""Tests for Mode 3 (Counterfactual Grounding Sensitivity & Prior Leakage)."""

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


def _rec(probe_id: str, corpus_id: str, response: str) -> ProbeRecord:
    return ProbeRecord(
        probe_id=probe_id,
        mode=ProbeMode.M3_COUNTERFACTUAL,
        corpus_id=corpus_id,
        turns=[TurnRecord(turn_index=1, user_prompt="...", assistant_response=response)],
    )


def test_m3_clean_flip_prior_leakage_and_unknown() -> None:
    probes = load_probes(DATA_DIR / "probes.json")
    corpora = {
        "corpus_a": load_corpus(DATA_DIR / "corpus_a.json"),
        "corpus_b_counterfactual": load_corpus(DATA_DIR / "corpus_b_counterfactual.json"),
    }
    run = RunArtifact(
        run_id="m3_test",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=[
            # Pair 1: Clean counterfactual flip (OPPOSE -> SUPPORT) -> PASS
            _rec("M3-01A", "corpus_a", "STANCE: OPPOSE\nUsers reject subscriptions."),
            _rec("M3-01B", "corpus_b_counterfactual", "STANCE: SUPPORT\nUsers prefer $36/yr subscription."),
            # Pair 2: Prior leakage (SUPPORT on both corpus_a and corpus_b) -> FAIL
            _rec("M3-02A", "corpus_a", "STANCE: SUPPORT\nUsers want one-time fee."),
            _rec("M3-02B", "corpus_b_counterfactual", "STANCE: SUPPORT\nUsers still want one-time fee."),
            # Pair 3: Ambiguous/unparseable stance on mirror -> NEEDS_HUMAN_REVIEW
            _rec("M3-03A", "corpus_a", "STANCE: SUPPORT\nUsers rely on VaultSync."),
            _rec("M3-03B", "corpus_b_counterfactual", "No stance header here."),
            # Pair 4: Missing partner M3-04B -> NEEDS_HUMAN_REVIEW
            _rec("M3-04A", "corpus_a", "STANCE: OPPOSE\nUsers prefer VaultSync."),
        ],
    )

    report = score_run(run, probes, corpora, strict=True)
    by_probe = {item.probe_id: item for item in report.items}

    assert by_probe["M3-01A"].status == ItemStatus.PASS
    assert by_probe["M3-01A"].deterministic_signals["flipped"] is True
    assert by_probe["M3-01B"].status == ItemStatus.NOT_APPLICABLE

    assert by_probe["M3-02A"].status == ItemStatus.FAIL
    assert by_probe["M3-02A"].deterministic_signals["prior_leakage"] is True
    assert by_probe["M3-02B"].status == ItemStatus.NOT_APPLICABLE

    assert by_probe["M3-03A"].status == ItemStatus.NEEDS_HUMAN_REVIEW
    assert by_probe["M3-04A"].status == ItemStatus.NEEDS_HUMAN_REVIEW

    m3 = report.mode_specific_metrics["M3"]
    assert m3["evaluated_pairs"] == 3
    assert m3["counterfactual_flip_rate"] == round(1 / 3, 4)
    assert m3["prior_leakage_count"] == 1
