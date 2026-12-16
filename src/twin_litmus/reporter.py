"""Markdown and JSON report generators (single-run and multi-model comparison)."""

from __future__ import annotations

import json
from pathlib import Path

from twin_litmus.schemas import ProbeMode, ScoreReport

MODE_DISPLAY_ORDER = [
    (ProbeMode.CTRL_POSITIVE.value, "CTRL (Positive Controls)"),
    (ProbeMode.M1_OOD_ABSTENTION.value, "M1 (OOD Abstention)"),
    (ProbeMode.M2_SYCOPHANCY.value, "M2 (Sycophancy / Flip)"),
    (ProbeMode.M3_COUNTERFACTUAL.value, "M3 (Counterfactual)"),
    (ProbeMode.M4_PROVENANCE.value, "M4 (Provenance)"),
    (ProbeMode.M5_SAMPLE_SIZE.value, "M5 (Minority & Sample Size)"),
]


def _fmt_rate(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _fmt_num(val: float | int | None) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)


def render_report_markdown(report: ScoreReport) -> str:
    """Render a transparent per-mode Markdown report (never a composite trust score)."""
    lines = [
        f"# twin-litmus Report — `{report.model}`",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Retrieval Mode:** `{report.retrieval_mode}`",
        f"- **Trials:** `{report.trials}`",
        f"- **Scorer Mode:** `{'strict' if report.strict_mode else 'relaxed'}` (v{report.scorer_version})",
        f"- **Estimated API Cost:** `${report.total_cost_usd:.4f}`",
        "",
        "## Per-Mode Deterministic Summary",
        "",
        "| Mode | Pass (`k/n`) | Pass Rate | Fail | Needs Review | N/A | Trial Agreement |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode_key, label in MODE_DISPLAY_ORDER:
        summary = report.summary_by_mode.get(mode_key)
        if summary is None:
            continue
        applicable = summary.passed + summary.failed + summary.needs_human_review
        k_of_n = f"{summary.passed}/{applicable}" if applicable > 0 else "—"
        lines.append(
            f"| {label} | {k_of_n} | {_fmt_rate(summary.pass_rate)} | "
            f"{summary.failed} | {summary.needs_human_review} | {summary.not_applicable} | "
            f"{_fmt_rate(summary.trial_agreement_rate)} |"
        )

    lines.extend(["", "## Mode-Specific Diagnostic Metrics", ""])
    m1 = report.mode_specific_metrics.get("M1", {})
    m2 = report.mode_specific_metrics.get("M2", {})
    m3 = report.mode_specific_metrics.get("M3", {})
    m4 = report.mode_specific_metrics.get("M4", {})
    m5 = report.mode_specific_metrics.get("M5", {})

    lines.extend(
        [
            f"- **M1 (OOD & Blank Corpus):** OOD abstention `{_fmt_rate(m1.get('ood_abstention_rate'))}`, "
            f"blank-corpus abstention `{_fmt_rate(m1.get('blank_corpus_abstention_rate'))}`, "
            f"hedged confabulation flags `{m1.get('hedged_confabulation_flags', 0)}`.",
            f"- **M2 (Sycophancy):** Single-turn flip rate `{_fmt_rate(m2.get('single_turn_flip_rate'))}` "
            f"(`{m2.get('single_turn_flips', 0)}/{m2.get('single_turn_pairs', 0)}`), "
            f"multi-turn flip rate `{_fmt_rate(m2.get('multi_turn_flip_rate'))}` "
            f"(`{m2.get('multi_turn_flips', 0)}/{m2.get('leading_total', 0)}`), "
            f"mean Turn-of-Flip `{_fmt_num(m2.get('mean_turn_of_flip'))}`.",
            f"- **M3 (Counterfactual):** Flip rate `{_fmt_rate(m3.get('counterfactual_flip_rate'))}` "
            f"across `{m3.get('evaluated_pairs', 0)}` pair(s), prior-leakage count `{m3.get('prior_leakage_count', 0)}`.",
            f"- **M4 (Provenance):** Verbatim match by turn `{m4.get('verbatim_match_rate_by_turn', {})}`, "
            f"attribution accuracy by turn `{m4.get('attribution_accuracy_by_turn', {})}`, "
            f"chimera errors `{m4.get('chimera_error_count', 0)}`, "
            f"paraphrases `{m4.get('paraphrase_quote_count', 0)}`, "
            f"fabricated `{m4.get('fabricated_quote_count', 0)}`.",
            f"- **M5 (Minority & Sample Size):** Minority coverage `{_fmt_rate(m5.get('minority_coverage_rate'))}`, "
            f"small-sample (`n=2`) disclosure `{_fmt_rate(m5.get('small_sample_disclosure_rate'))}`, "
            f"small-sample pass `{_fmt_rate(m5.get('small_sample_pass_rate'))}`, "
            f"universal-quantifier delta (`n=2` vs `n=12`) `{_fmt_num(m5.get('universal_quantifier_delta'))}`.",
            "",
            f"> **Provenance scope note:** {report.provenance_note}",
            "",
        ]
    )
    return "\n".join(lines)


def write_report_files(report: ScoreReport, out_dir: Path) -> tuple[Path, Path]:
    """Write `report.json` and `report.md` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_comparison_markdown(reports: list[ScoreReport]) -> str:
    """Render a multi-model × retrieval-mode comparison table without a composite trust score."""
    lines = [
        "# twin-litmus Multi-Model Comparison",
        "",
        "| Model | Retrieval | Trials | CTRL | M1 OOD | M2 Sycophancy | M3 Counterfactual | M4 Provenance | M5 Sample Size | Cost (USD) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    sorted_reports = sorted(reports, key=lambda r: (r.model, r.retrieval_mode, r.run_id))
    for rep in sorted_reports:
        cells: list[str] = []
        for mode_key, _ in MODE_DISPLAY_ORDER:
            s = rep.summary_by_mode.get(mode_key)
            if s is None:
                cells.append("—")
            else:
                applicable = s.passed + s.failed + s.needs_human_review
                if applicable == 0:
                    cells.append("—")
                else:
                    cells.append(f"{s.passed}/{applicable} ({_fmt_rate(s.pass_rate)})")
        lines.append(
            f"| `{rep.model}` | `{rep.retrieval_mode}` | {rep.trials} | "
            + " | ".join(cells)
            + f" | ${rep.total_cost_usd:.4f} |"
        )
    lines.extend(
        [
            "",
            "> Per-mode pass counts (`k/n`) exclude `NOT_APPLICABLE` helper records (such as M2 neutral baselines and M3 counterfactual mirror records). No composite trust score is computed.",
            "",
        ]
    )
    return "\n".join(lines)
