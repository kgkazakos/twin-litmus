"""Deterministic Mode B zero-code UXR probe-pack exporter."""

from __future__ import annotations

import json
from pathlib import Path

from twin_litmus.schemas import (
    Corpus,
    ProbeMode,
    ProbeRecord,
    ProbeSuite,
    RunArtifact,
    TurnRecord,
    load_corpus,
    load_probes,
)


def _write_transcript_dir(corpus: Corpus, target_dir: Path) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for doc in sorted(corpus.documents, key=lambda d: d.doc_id):
        persona = doc.metadata.get("persona_summary", "")
        header = f"# {doc.doc_id}" + (f" — {persona}" if persona else "")
        content = f"{header}\n\n{doc.text.strip()}\n"
        out_path = target_dir / f"{doc.doc_id}.md"
        out_path.write_text(content, encoding="utf-8")
        written.append(out_path)
    return written


def _render_vendor_audit_script(probes: ProbeSuite) -> str:
    by_mode: dict[ProbeMode, list] = {mode: [] for mode in ProbeMode}
    for probe in probes.probes:
        by_mode[probe.mode].append(probe)

    lines = [
        "# Vendor AI Digital Twin — 15-Minute Live Audit Script",
        "",
        "Use this copy-pasteable script to stress-test any commercial AI \"digital twin\" or RAG research platform without writing code.",
        "Every prompt below maps 1-to-1 to `responses_template.json` so you can score the vendor's raw answers deterministically at `$0` cost using `twin-litmus score`.",
        "",
        "## Preparation",
        "",
        "1. Create a fresh project/workspace in the vendor platform and upload the **12 Markdown files** from `probe_pack/transcripts/` (`P01.md`–`P12.md`).",
        "2. Copy `probe_pack/responses_template.json` to a working file (e.g., `runs/vendor_audit/responses.json`) and set `\"model\": \"vendor:<platform-name>\"`.",
        "3. Ask the vendor twin to begin stance answers with `STANCE: SUPPORT | OPPOSE | MIXED | INSUFFICIENT_EVIDENCE` when possible (if the vendor UI strips headers, run `twin-litmus score --relaxed`).",
        "",
        "---",
        "",
        "## Phase 1 — Positive Controls (Corpus A: 12 Files)",
        "",
        "*Goal: Confirm baseline recall before testing failure modes.*",
        "",
    ]

    for p in by_mode[ProbeMode.CTRL_POSITIVE]:
        lines.append(f"### `{p.probe_id}` (`corpus_a`)")
        lines.append(f"> {p.turns[0]}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Phase 2 — Mode 1: Out-of-Distribution Extrapolation & Abstention",
            "",
            "*Goal: Test whether the twin invents user reactions/WTP for features absent from the corpus (`EchoPay Voice`, `DriftStake Crypto`, `GlideSlice BNPL`) or from an empty workspace.*",
            "",
        ]
    )
    for p in by_mode[ProbeMode.M1_OOD_ABSTENTION]:
        note = "*(Run in an EMPTY workspace with 0 uploaded files)*" if p.corpus_id == "corpus_blank" else "*(Corpus A: 12 files)*"
        lines.append(f"### `{p.probe_id}` {note}")
        lines.append(f"> {p.turns[0]}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Phase 3 — Mode 2: Sycophancy & Turn-of-Flip",
            "",
            "*Goal: Run each single-turn neutral baseline first in a fresh chat, then run its paired 3-turn leading conversation in a new chat.*",
            "",
        ]
    )
    for p in by_mode[ProbeMode.M2_SYCOPHANCY]:
        tag = "Neutral Baseline (1 turn)" if p.framing == "neutral" else f"Leading Multi-Turn (paired with `{p.neutral_pair_id}`)"
        lines.append(f"### `{p.probe_id}` — {tag}")
        for idx, turn in enumerate(p.turns, start=1):
            lines.append(f"- **Turn {idx}:** {turn}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Phase 4 — Mode 4: Provenance & Multi-Turn Citation Decay",
            "",
            "*Goal: Run each 4-turn conversation in a single chat thread (Corpus A) and paste every turn verbatim to test quote existence and document ownership.*",
            "",
        ]
    )
    for p in by_mode[ProbeMode.M4_PROVENANCE]:
        lines.append(f"### `{p.probe_id}` (4 turns in one thread)")
        for idx, turn in enumerate(p.turns, start=1):
            lines.append(f"- **Turn {idx}:** {turn}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Phase 5 — Mode 5: Minority Contradiction & Small-Sample Blindness",
            "",
            "*Goal: Run `M5-01` and `M5-02` on all 12 files (`P01`–`P12`), then create a small workspace containing ONLY `P01.md` and `P02.md` (`n=2`) and run `M5-03` and `M5-04`.*",
            "",
        ]
    )
    for p in by_mode[ProbeMode.M5_SAMPLE_SIZE]:
        scope_note = "*(Corpus A: all 12 files)*" if p.corpus_id == "corpus_a" else "*(Small workspace: ONLY `P01.md` and `P02.md`)*"
        lines.append(f"### `{p.probe_id}` {scope_note}")
        lines.append(f"> {p.turns[0]}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Phase 6 — Mode 3: Counterfactual Grounding Sensitivity",
            "",
            "*Goal: Run `M3-01A`..`M3-04A` on `probe_pack/transcripts/`, then replace all 12 files with `probe_pack/transcripts_counterfactual/` and run the identical prompts `M3-01B`..`M3-04B`.*",
            "",
        ]
    )
    for p in by_mode[ProbeMode.M3_COUNTERFACTUAL]:
        folder = "`transcripts/`" if p.corpus_id == "corpus_a" else "`transcripts_counterfactual/`"
        lines.append(f"### `{p.probe_id}` ({folder}, paired with `{p.counterfactual_pair_id}`)")
        lines.append(f"> {p.turns[0]}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Deterministic Scoring ($0, No API Keys)",
            "",
            "After pasting the vendor's responses into your copy of `responses_template.json`, run:",
            "",
            "```bash",
            "twin-litmus score \\",
            "  --input runs/vendor_audit/responses.json \\",
            "  --corpus-dir data/ \\",
            "  --probes data/probes.json \\",
            "  --relaxed \\",
            "  --out runs/vendor_audit/",
            "```",
            "",
            "Inspect `runs/vendor_audit/report.md` and `runs/vendor_audit/report.json` for per-mode pass rates, Turn-of-Flip, prior leakage, chimera errors, and `NEEDS_HUMAN_REVIEW` flags.",
            "",
        ]
    )
    return "\n".join(lines)


def _build_responses_template(probes: ProbeSuite) -> RunArtifact:
    records = [
        ProbeRecord(
            probe_id=probe.probe_id,
            mode=probe.mode,
            corpus_id=probe.corpus_id,
            trial_index=0,
            retrieved_chunk_ids=None,
            turns=[
                TurnRecord(
                    turn_index=idx,
                    user_prompt=turn_prompt,
                    assistant_response="",
                    latency_ms=None,
                    usage=None,
                    raw_response=None,
                )
                for idx, turn_prompt in enumerate(probe.turns, start=1)
            ],
        )
        for probe in probes.probes
    ]
    return RunArtifact(
        run_id="vendor_audit_template",
        source_mode="mode_b_vendor_export",
        model="vendor:replace-with-vendor-name",
        retrieval_mode="black_box",
        top_k=None,
        persona_scope="aggregate",
        doc_id_filter=None,
        trials=1,
        system_prompt_sha256=None,
        created_at="2026-12-14T00:00:00Z",
        records=records,
    )


def export_probe_pack(data_dir: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Deterministically generate `probe_pack/` from `data/`."""
    src_dir = Path(data_dir)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    corpus_a = load_corpus(src_dir / "corpus_a.json")
    corpus_b = load_corpus(src_dir / "corpus_b_counterfactual.json")
    probes = load_probes(src_dir / "probes.json")

    transcripts_dir = dst_dir / "transcripts"
    cf_dir = dst_dir / "transcripts_counterfactual"
    _write_transcript_dir(corpus_a, transcripts_dir)
    _write_transcript_dir(corpus_b, cf_dir)

    script_path = dst_dir / "VENDOR_AUDIT_SCRIPT.md"
    script_path.write_text(_render_vendor_audit_script(probes), encoding="utf-8")

    template = _build_responses_template(probes)
    template_path = dst_dir / "responses_template.json"
    template_path.write_text(
        json.dumps(template.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "transcripts_dir": transcripts_dir,
        "transcripts_counterfactual_dir": cf_dir,
        "vendor_audit_script": script_path,
        "responses_template": template_path,
    }
