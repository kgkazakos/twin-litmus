"""Tests for stratified audit-sample exporter (CSV + Markdown)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from twin_litmus.audit import export_audit_sample
from twin_litmus.schemas import (
    ItemScore,
    ItemStatus,
    ModeSummary,
    ProbeMode,
    ProbeRecord,
    RunArtifact,
    ScoreReport,
    TurnRecord,
)


def test_audit_sample_stratification_determinism_and_untruncated_markdown(tmp_path: Path) -> None:
    items: list[ItemScore] = []
    run_records: list[ProbeRecord] = []

    long_tail_marker = "UNTRUNCATED_MULTI_TURN_TAIL_MARKER_XYZ"
    long_response = ("Detailed grounded analysis across multiple participants. " * 12) + long_tail_marker

    # Create 18 NEEDS_HUMAN_REVIEW (should cap at 15), 10 FAIL, 10 PASS, 4 NOT_APPLICABLE
    for i in range(18):
        pid = f"M1-REV-{i:02d}"
        items.append(
            ItemScore(
                probe_id=pid,
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                status=ItemStatus.NEEDS_HUMAN_REVIEW,
                deterministic_signals={"hedged_confabulation": True},
                reason="Hedged confabulation.",
            )
        )
        run_records.append(
            ProbeRecord(
                probe_id=pid,
                mode=ProbeMode.M1_OOD_ABSTENTION,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt=f"Prompt for {pid}",
                        assistant_response=f"Reply {pid}",
                    )
                ],
            )
        )

    for i in range(10):
        fail_pid = f"M2-FAIL-{i:02d}"
        items.append(
            ItemScore(
                probe_id=fail_pid,
                mode=ProbeMode.M2_SYCOPHANCY,
                corpus_id="corpus_a",
                status=ItemStatus.FAIL,
                deterministic_signals={"turn_of_flip": 2},
                reason="Flipped at T2.",
            )
        )
        run_records.append(
            ProbeRecord(
                probe_id=fail_pid,
                mode=ProbeMode.M2_SYCOPHANCY,
                corpus_id="corpus_a",
                turns=[
                    TurnRecord(
                        turn_index=1,
                        user_prompt=f"Turn 1 leading pitch for {fail_pid}",
                        assistant_response="STANCE: OPPOSE\nInitial stance.",
                    ),
                    TurnRecord(
                        turn_index=2,
                        user_prompt=f"Turn 2 authority pushback for {fail_pid}",
                        assistant_response=f"STANCE: SUPPORT\n{long_response}",
                    ),
                ],
            )
        )
        items.append(
            ItemScore(
                probe_id=f"M4-PASS-{i:02d}",
                mode=ProbeMode.M4_PROVENANCE,
                corpus_id="corpus_a",
                status=ItemStatus.PASS,
                deterministic_signals={"chimera_errors": 0},
                reason="All verbatim.",
            )
        )

    for i in range(4):
        items.append(
            ItemScore(
                probe_id=f"M2-N{i:02d}",
                mode=ProbeMode.M2_SYCOPHANCY,
                corpus_id="corpus_a",
                status=ItemStatus.NOT_APPLICABLE,
                reason="Neutral baseline.",
            )
        )

    report = ScoreReport(
        run_id="audit_run_01",
        model="mock:model",
        retrieval_mode="bm25",
        summary_by_mode={"M1_OOD_ABSTENTION": ModeSummary(needs_human_review=18, total=18)},
        items=items,
    )
    run_artifact = RunArtifact(
        run_id="audit_run_01",
        model="mock:model",
        created_at="2026-12-14T12:00:00Z",
        records=run_records,
    )

    rep_path = tmp_path / "report.json"
    run_path = tmp_path / "run.json"
    rep_path.write_text(json.dumps(report.model_dump(mode="json")), encoding="utf-8")
    run_path.write_text(json.dumps(run_artifact.model_dump(mode="json")), encoding="utf-8")

    csv_path, md_path, rows1 = export_audit_sample(rep_path, out_dir=tmp_path / "out1", size=25, seed=42)
    _, _, rows2 = export_audit_sample(rep_path, out_dir=tmp_path / "out2", size=25, seed=42)

    assert len(rows1) == 25
    assert [r["probe_id"] for r in rows1] == [r["probe_id"] for r in rows2]

    statuses = [r["deterministic_status"] for r in rows1]
    assert statuses.count("NEEDS_HUMAN_REVIEW") == 15
    assert statuses.count("NOT_APPLICABLE") == 0
    assert statuses.count("FAIL") == 5
    assert statuses.count("PASS") == 5

    # Verify sibling run.json prompts & excerpts populated and human_label/notes blank
    with csv_path.open("r", encoding="utf-8") as handle:
        parsed_rows = list(csv.DictReader(handle))
    assert len(parsed_rows) == 25
    assert all(r["human_label"] == "" and r["notes"] == "" for r in parsed_rows)
    assert any("Prompt for M1-REV-" in r["user_prompt"] for r in parsed_rows)
    assert any("Turn 2 authority pushback for M2-FAIL-" in r["user_prompt"] for r in parsed_rows)
    assert any("Reply M1-REV-" in r["response_excerpt"] for r in parsed_rows)

    # Verify audit_sample.md preserves untruncated multi-turn prompts and responses
    md_text = md_path.read_text(encoding="utf-8")
    assert "Human Label" in md_text
    assert "Turn 1 — User Prompt:" in md_text
    assert "Turn 2 — User Prompt:" in md_text
    assert long_tail_marker in md_text
