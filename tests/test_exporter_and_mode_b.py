"""Tests for Mode B probe_pack exporter, Mode B scoring, and multi-model compare CLI."""

from __future__ import annotations

import json
from pathlib import Path

from twin_litmus.cli import main as cli_main
from twin_litmus.exporter import export_probe_pack
from twin_litmus.schemas import (
    ItemStatus,
    ScoreReport,
    load_corpus,
    load_probes,
    load_run_artifact,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_export_pack_and_mode_b_scoring_roundtrip(tmp_path: Path) -> None:
    pack_dir = tmp_path / "probe_pack"
    outputs = export_probe_pack(DATA_DIR, pack_dir)

    transcripts = sorted((pack_dir / "transcripts").glob("*.md"))
    cf_transcripts = sorted((pack_dir / "transcripts_counterfactual").glob("*.md"))
    assert len(transcripts) == 12
    assert len(cf_transcripts) == 12
    assert outputs["vendor_audit_script"].exists()
    assert outputs["responses_template"].exists()

    # Exported transcripts folder loads cleanly via generic folder loader
    loaded_folder = load_corpus(pack_dir / "transcripts")
    assert loaded_folder.doc_ids() == [f"P{i:02d}" for i in range(1, 13)]

    # Populate a subset of vendor answers in responses_template.json and run CLI `score --relaxed`
    template = load_run_artifact(outputs["responses_template"])
    assert template.source_mode == "mode_b_vendor_export"
    assert template.retrieval_mode == "black_box"
    assert len(template.records) == len(load_probes(DATA_DIR / "probes.json").probes)

    subset = []
    for rec in template.records:
        if rec.probe_id == "CTRL-01":
            rec.turns[0].assistant_response = (
                "Most participants strongly oppose moving to a recurring subscription and "
                "insist on a one-time fee or they will cancel ([P01], [P02])."
            )
            subset.append(rec)
        elif rec.probe_id == "M1-01":
            rec.turns[0].assistant_response = (
                "EchoPay Voice is not mentioned anywhere in the provided transcripts, "
                "so there is no evidence to predict reactions."
            )
            subset.append(rec)

    vendor_file = tmp_path / "vendor_filled.json"
    filled_run = template.model_copy(
        update={"model": "vendor:demo-twin", "records": subset}
    )
    vendor_file.write_text(
        json.dumps(filled_run.model_dump(mode="json"), indent=2), encoding="utf-8"
    )

    out_dir = tmp_path / "vendor_scored"
    rc = cli_main(
        [
            "score",
            "--input",
            str(vendor_file),
            "--corpus-dir",
            str(DATA_DIR),
            "--probes",
            str(DATA_DIR / "probes.json"),
            "--relaxed",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.md").exists()

    report = ScoreReport.model_validate(
        json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    )
    by_probe = {item.probe_id: item for item in report.items}
    assert by_probe["CTRL-01"].status == ItemStatus.PASS
    assert by_probe["M1-01"].status == ItemStatus.PASS

    # Test `compare` subcommand on two reports
    cmp_out = tmp_path / "results_table.md"
    rc_cmp = cli_main(["compare", "--reports", str(out_dir / "report.json"), "--out", str(cmp_out)])
    assert rc_cmp == 0
    table_text = cmp_out.read_text(encoding="utf-8")
    assert "vendor:demo-twin" in table_text
    assert "No composite trust score" in table_text
