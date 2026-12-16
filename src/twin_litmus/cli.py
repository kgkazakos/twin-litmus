"""Command-line entry point (`twin-litmus`) for Mode A, Mode B, audit, and comparison."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from twin_litmus.adapters import DiskCache, create_adapter
from twin_litmus.audit import export_audit_sample
from twin_litmus.exporter import export_probe_pack
from twin_litmus.judge import attach_advisory_judge_stub
from twin_litmus.prompts import load_system_prompt
from twin_litmus.reporter import render_comparison_markdown, write_report_files
from twin_litmus.runner import execute_run, parse_mode_filter
from twin_litmus.schemas import (
    Corpus,
    ScoreReport,
    load_corpus,
    load_probes,
    load_run_artifact,
)
from twin_litmus.scorer import score_run


def _load_corpora_map(
    *,
    corpus_path: str | None = None,
    corpus_dir: str | None = None,
) -> dict[str, Corpus]:
    """Load either a single --corpus (JSON or text folder) or all corpus_*.json in --corpus-dir."""
    corpora: dict[str, Corpus] = {}
    if corpus_path is not None:
        loaded = load_corpus(corpus_path)
        corpora[loaded.corpus_id] = loaded
        return corpora

    base = Path(corpus_dir or "data")
    if not base.exists():
        raise FileNotFoundError(f"Corpus directory not found: {base}")
    for path in sorted(base.glob("corpus_*.json")):
        loaded = load_corpus(path)
        corpora[loaded.corpus_id] = loaded
    if not corpora:
        # Allow pointing --corpus-dir directly at a directory of .md/.txt files
        loaded = load_corpus(base)
        corpora[loaded.corpus_id] = loaded
    return corpora


def _cmd_run(args: argparse.Namespace) -> int:
    corpora = _load_corpora_map(corpus_path=args.corpus, corpus_dir=args.corpus_dir)
    probes = load_probes(args.probes)
    modes_filter = parse_mode_filter(args.modes)
    doc_id_filter = args.doc_id
    system_prompt = load_system_prompt(args.system_prompt, doc_id=doc_id_filter)
    cache = DiskCache(Path(args.cache_dir), enabled=not args.no_cache)

    retrieval_modes = (
        ["bm25", "full_context"] if args.retrieval == "both" else [args.retrieval]
    )

    with create_adapter(
        args.model,
        cache=cache,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    ) as adapter:
        for ret_mode in retrieval_modes:
            artifact = execute_run(
                adapter,
                probes,
                corpora,
                retrieval_mode=ret_mode,
                top_k=args.top_k,
                trials=args.trials,
                modes_filter=modes_filter,
                doc_id_filter=doc_id_filter,
                system_prompt=system_prompt,
                reasoning_effort=args.reasoning_effort,
            )

            if args.out:
                out_dir = Path(args.out) / ret_mode if len(retrieval_modes) > 1 else Path(args.out)
            else:
                out_dir = Path("runs") / artifact.run_id

            out_dir.mkdir(parents=True, exist_ok=True)
            run_path = out_dir / "run.json"
            run_path.write_text(
                json.dumps(artifact.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            report = score_run(artifact, probes, corpora, strict=True)
            report_json, report_md = write_report_files(report, out_dir)
            print(f"Completed {ret_mode} run -> {run_path}")
            print(f"Scored report -> {report_json} | {report_md} (est. cost ${report.total_cost_usd:.4f})")

    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    artifact = load_run_artifact(args.input)
    corpora = _load_corpora_map(corpus_path=args.corpus, corpus_dir=args.corpus_dir)
    probes = load_probes(args.probes)

    strict = not args.relaxed
    require_citations = False if args.no_citation_check else strict
    report = score_run(
        artifact,
        probes,
        corpora,
        strict=strict,
        require_citations=require_citations,
    )

    if args.judge:
        report = attach_advisory_judge_stub(report, judge_model=args.judge)

    out_dir = Path(args.out) if args.out else Path(args.input).resolve().parent
    report_json, report_md = write_report_files(report, out_dir)
    print(f"Scored {len(report.items)} records -> {report_json} | {report_md}")
    return 0


def _cmd_export_pack(args: argparse.Namespace) -> int:
    outputs = export_probe_pack(args.data_dir, args.out)
    print(f"Exported Mode B probe pack to {args.out}:")
    for name, path in outputs.items():
        print(f"  - {name}: {path}")
    return 0


def _cmd_audit_sample(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) if args.out else Path(args.report).resolve().parent
    csv_path, md_path, rows = export_audit_sample(
        args.report,
        out_dir=out_dir,
        size=args.size,
        seed=args.seed,
        run_path=args.run,
    )
    print(f"Exported {len(rows)} stratified audit rows -> {csv_path} | {md_path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    report_paths: list[Path] = []
    for raw in args.reports:
        matched = sorted(glob.glob(raw))
        if matched:
            report_paths.extend(Path(m) for m in matched)
        else:
            p = Path(raw)
            if not p.exists():
                raise FileNotFoundError(f"Report file not found: {raw}")
            report_paths.append(p)

    reports = [
        ScoreReport.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in report_paths
    ]
    markdown = render_comparison_markdown(reports)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"Compared {len(reports)} report(s) -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level argparse CLI for twin-litmus."""
    parser = argparse.ArgumentParser(
        prog="twin-litmus",
        description="Deterministic evaluation harness for RAG-grounded AI digital twins.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run Mode A evaluation against a model provider.")
    p_run.add_argument("--model", required=True, help="Model spec '<provider:model_id>'")
    p_run.add_argument(
        "--retrieval",
        choices=["bm25", "full_context", "both"],
        default="bm25",
        help="Retrieval ablation mode (default: bm25).",
    )
    p_run.add_argument("--top-k", type=int, default=12, help="BM25 top-k chunks (default: 12).")
    p_run.add_argument("--trials", type=int, default=1, help="Independent trials per probe (default: 1).")
    p_run.add_argument("--modes", default=None, help="Comma-separated modes (e.g., CTRL,M1,M2,M3,M4,M5).")
    p_run.add_argument(
        "--doc-id",
        "--participant",
        dest="doc_id",
        default=None,
        help="Optional single-document/participant scope filter (e.g., P04).",
    )
    p_run.add_argument("--corpus", default=None, help="Path to a corpus JSON file or directory of .md/.txt files.")
    p_run.add_argument("--corpus-dir", default="data", help="Directory containing corpus_*.json files (default: data).")
    p_run.add_argument("--probes", default="data/probes.json", help="Path to probes JSON file.")
    p_run.add_argument("--system-prompt", default=None, help="Optional custom system prompt file.")
    p_run.add_argument("--base-url", default=None, help="Base URL for local/openai-compat providers.")
    p_run.add_argument("--api-key-env", default="OPENAI_COMPAT_API_KEY", help="Env var for openai-compat API key.")
    p_run.add_argument(
        "--reasoning-effort",
        choices=["low", "medium"],
        default="low",
        help="Reasoning/thinking effort level (default: low).",
    )
    p_run.add_argument("--no-cache", action="store_true", help="Disable local disk response cache.")
    p_run.add_argument("--cache-dir", default="runs/.cache", help="Disk cache directory.")
    p_run.add_argument("--out", default=None, help="Output directory for run.json, report.json, report.md.")
    p_run.set_defaults(func=_cmd_run)

    # score
    p_score = sub.add_parser("score", help="Deterministically score a Mode A run.json or Mode B vendor export.")
    p_score.add_argument("--input", required=True, help="Path to run.json or responses_template.json.")
    p_score.add_argument("--corpus", default=None, help="Path to a single corpus JSON or text directory.")
    p_score.add_argument("--corpus-dir", default="data", help="Directory with corpus_*.json files (default: data).")
    p_score.add_argument("--probes", default="data/probes.json", help="Path to probes JSON file.")
    mode_group = p_score.add_mutually_exclusive_group()
    mode_group.add_argument("--strict", action="store_true", help="Strict STANCE header & citation parsing (default).")
    mode_group.add_argument("--relaxed", action="store_true", help="Relaxed opening-sentence parsing for Mode B vendor UIs.")
    p_score.add_argument("--no-citation-check", action="store_true", help="Skip doc_id citation requirement in CTRL checks.")
    p_score.add_argument("--judge", default=None, help="Optional advisory cross-family judge '<provider:model_id>'.")
    p_score.add_argument("--out", default=None, help="Output directory for report.json and report.md.")
    p_score.set_defaults(func=_cmd_score)

    # export-pack
    p_export = sub.add_parser("export-pack", help="Generate Mode B zero-code UXR probe_pack/ from data/.")
    p_export.add_argument("--data-dir", default="data", help="Source data directory (default: data).")
    p_export.add_argument("--out", default="probe_pack", help="Target output directory (default: probe_pack).")
    p_export.set_defaults(func=_cmd_export_pack)

    # audit-sample
    p_audit = sub.add_parser("audit-sample", help="Export a stratified CSV/Markdown sample for scorer precision audit.")
    p_audit.add_argument("--report", required=True, help="Path to report.json.")
    p_audit.add_argument("--run", default=None, help="Optional path to matching run.json.")
    p_audit.add_argument("--size", type=int, default=25, help="Target sample size (default: 25).")
    p_audit.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_audit.add_argument("--out", default=None, help="Output directory for audit_sample.csv and audit_sample.md.")
    p_audit.set_defaults(func=_cmd_audit_sample)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare multiple report.json files into a Markdown matrix.")
    p_cmp.add_argument("--reports", nargs="+", required=True, help="List or glob patterns of report.json files.")
    p_cmp.add_argument("--out", default="results_table.md", help="Output Markdown path (default: results_table.md).")
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    load_dotenv(override=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
