"""Optional advisory cross-family judge interface stub.

Deterministic Python checks are always authoritative. An optional judge writes
exclusively to `ItemScore.advisory_judge` without altering deterministic `status`,
and strictly forbids judging a model with a judge from the same provider family.
"""

from __future__ import annotations

from twin_litmus.adapters import parse_model_spec
from twin_litmus.schemas import ItemStatus, ScoreReport


def enforce_cross_family(judge_model: str, target_model: str) -> tuple[str, str]:
    """Validate that the advisory judge comes from a different provider than the target model."""
    judge_provider, _ = parse_model_spec(judge_model)
    target_provider, _ = parse_model_spec(target_model)
    if judge_provider == target_provider:
        raise ValueError(
            f"Self-family judging is prohibited: judge '{judge_model}' shares provider "
            f"'{judge_provider}' with target model '{target_model}'."
        )
    return judge_provider, target_provider


def attach_advisory_judge_stub(
    report: ScoreReport,
    *,
    judge_model: str,
) -> ScoreReport:
    """Validate cross-family constraint and attach advisory placeholder metadata on review items.

    Never modifies deterministic `ItemScore.status`.
    """
    enforce_cross_family(judge_model, report.model)
    updated_items = []
    for item in report.items:
        if item.status == ItemStatus.NEEDS_HUMAN_REVIEW:
            updated_items.append(
                item.model_copy(
                    update={
                        "advisory_judge": {
                            "judge_model": judge_model,
                            "advisory_only": True,
                            "verdict": "UNRUN_STUB",
                            "note": "Advisory judge stub only; deterministic status unchanged.",
                        }
                    }
                )
            )
        else:
            updated_items.append(item)
    return report.model_copy(update={"items": updated_items})
