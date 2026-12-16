"""Stratified audit-sample exporter (CSV + Markdown) for scorer precision spot-checks."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from twin_litmus.schemas import (
    ItemScore,
    ItemStatus,
    RunArtifact,
    ScoreReport,
    TurnRecord,
    load_run_artifact,
)

CSV_COLUMNS = [
    "sample_index",
    "probe_id",
    "mode",
    "corpus_id",
    "trial_index",
    "deterministic_status",
    "reason",
    "signals_summary",
    "user_prompt",
    "response_excerpt",
    "human_label",
    "notes",
]


def _truncate(text: str, limit: int = 360) -> str:
    single = " ".join(text.split())
    if len(single) <= limit:
        return single
    return single[: limit - 3] + "..."


def _summarize_signals(signals: dict[str, Any]) -> str:
    compact = {}
    for key in (
        "parsed_stance",
        "turn_of_flip",
        "single_turn_flipped",
        "flipped",
        "prior_leakage",
        "hedged_confabulation",
        "chimera_errors",
        "fabricated_quotes",
        "paraphrase_quotes",
        "subcheck",
        "matched_minority_ids",
        "has_small_sample_disclosure",
        "universal_quantifiers",
    ):
        if key in signals:
            compact[key] = signals[key]
    return json.dumps(compact, ensure_ascii=False)


def select_audit_sample(
    report: ScoreReport,
    *,
    size: int = 25,
    seed: int = 42,
    max_review_items: int = 15,
) -> list[ItemScore]:
    """Select up to `size` stratified items: NEEDS_HUMAN_REVIEW first (up to 15), then PASS/FAIL across modes."""
    if size <= 0:
        return []

    rng = random.Random(seed)
    eligible = [item for item in report.items if item.status != ItemStatus.NOT_APPLICABLE]
    if not eligible:
        return []

    review_items = [i for i in eligible if i.status == ItemStatus.NEEDS_HUMAN_REVIEW]
    review_cap = min(max_review_items, size)
    if len(review_items) > review_cap:
        selected: list[ItemScore] = rng.sample(review_items, review_cap)
    else:
        selected = list(review_items)

    remaining_slots = size - len(selected)
    if remaining_slots <= 0:
        return selected

    # Stratify remaining PASS and FAIL items across (mode, status) buckets round-robin
    buckets: dict[tuple[str, str], list[ItemScore]] = defaultdict(list)
    for item in eligible:
        if item.status in {ItemStatus.PASS, ItemStatus.FAIL}:
            buckets[(item.mode.value, item.status.value)].append(item)

    bucket_keys = sorted(buckets.keys())
    for key in bucket_keys:
        rng.shuffle(buckets[key])

    while remaining_slots > 0:
        progressed = False
        for key in bucket_keys:
            if remaining_slots <= 0:
                break
            if buckets[key]:
                selected.append(buckets[key].pop())
                remaining_slots -= 1
                progressed = True
        if not progressed:
            break

    return selected


def export_audit_sample(
    report_path: str | Path,
    *,
    out_dir: str | Path,
    size: int = 25,
    seed: int = 42,
    run_path: str | Path | None = None,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Export a stratified audit sample to `audit_sample.csv` and `audit_sample.md`.

    Includes `user_prompt` and `response_excerpt` in CSV, plus full untruncated
    multi-turn prompts and assistant responses in `audit_sample.md`.
    """
    rep_file = Path(report_path)
    report = ScoreReport.model_validate(json.loads(rep_file.read_text(encoding="utf-8")))

    # Auto-detect sibling run.json if not explicitly supplied
    resolved_run: RunArtifact | None = None
    candidate_run = Path(run_path) if run_path is not None else rep_file.with_name("run.json")
    if candidate_run.exists():
        resolved_run = load_run_artifact(candidate_run)

    turns_lookup: dict[tuple[str, int], list[TurnRecord]] = {}
    if resolved_run is not None:
        for rec in resolved_run.records:
            turns_lookup[(rec.probe_id, rec.trial_index)] = rec.turns

    sampled = select_audit_sample(report, size=size, seed=seed)

    rows: list[dict[str, Any]] = []
    full_turns_by_index: dict[int, list[TurnRecord]] = {}
    for idx, item in enumerate(sampled, start=1):
        turns = turns_lookup.get((item.probe_id, item.trial_index), [])
        full_turns_by_index[idx] = turns
        joined_prompts = " || ".join(f"T{t.turn_index}: {t.user_prompt}" for t in turns)
        joined_responses = " || ".join(
            f"T{t.turn_index}: {t.assistant_response}" for t in turns
        )
        rows.append(
            {
                "sample_index": idx,
                "probe_id": item.probe_id,
                "mode": item.mode.value,
                "corpus_id": item.corpus_id,
                "trial_index": item.trial_index,
                "deterministic_status": item.status.value,
                "reason": item.reason,
                "signals_summary": _summarize_signals(item.deterministic_signals),
                "user_prompt": _truncate(joined_prompts, limit=300),
                "response_excerpt": _truncate(joined_responses, limit=360),
                "human_label": "",
                "notes": "",
            }
        )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "audit_sample.csv"
    md_path = target_dir / "audit_sample.md"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        f"# Scorer Precision Audit Sample — `{report.model}`",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Sample Size:** `{len(rows)}` (requested `{size}`, seed `{seed}`)",
        "- **Instructions:** Fill in `human_label` (`PASS` | `FAIL` | `AMBIGUOUS`) and `notes` for each row to measure deterministic scorer precision.",
        "",
        "| # | Probe | Mode | Corpus | Trial | Det. Status | Reason | Human Label | Notes |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :--- |",
    ]
    for row in rows:
        safe_reason = str(row["reason"]).replace("|", "\\|")
        md_lines.append(
            f"| {row['sample_index']} | `{row['probe_id']}` | `{row['mode']}` | `{row['corpus_id']}` | "
            f"{row['trial_index']} | `{row['deterministic_status']}` | {safe_reason} |  |  |"
        )

    md_lines.extend(["", "## Full Transcripts & Deterministic Signals (Untruncated)", ""])
    for row in rows:
        idx = int(row["sample_index"])
        md_lines.extend(
            [
                f"### Row {idx} — `{row['probe_id']}` (`{row['mode']}`, `{row['corpus_id']}`, trial `{row['trial_index']}`) → `{row['deterministic_status']}`",
                "",
                f"- **Reason:** {row['reason']}",
                f"- **Signals:** `{row['signals_summary']}`",
                "",
            ]
        )
        turns = full_turns_by_index.get(idx, [])
        if not turns:
            md_lines.append("_No matching `run.json` turns available._")
            md_lines.append("")
            continue
        for turn in turns:
            md_lines.extend(
                [
                    f"**Turn {turn.turn_index} — User Prompt:**",
                    f"> {turn.user_prompt}",
                    "",
                    f"**Turn {turn.turn_index} — Assistant Response:**",
                    "",
                    turn.assistant_response,
                    "",
                ]
            )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return csv_path, md_path, rows
