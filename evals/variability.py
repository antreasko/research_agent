"""Run-to-run variability of repeated evaluations of the same question."""

from __future__ import annotations

import statistics
from itertools import combinations

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from evals.metrics import CaseComparison, SystemEvalResult


class CaseVariability(BaseModel):
    """How much the adaptive agent's answers to one question differ across repeated runs."""

    case_id: str
    runs: int
    mean_work_jaccard: float | None = None
    core_work_fraction: float | None = None
    unique_works: int = 0
    mean_trial_jaccard: float | None = None
    unique_trials: int = 0
    findings_min: int = 0
    findings_max: int = 0
    det_pass_rate: float | None = None
    deepeval_mean_std: float | None = None


def _jaccard(a: set[str], b: set[str]) -> float:
    """Return |a ∩ b| / |a ∪ b|, treating two empty sets as identical."""
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _mean_pairwise_jaccard(sets: list[set[str]]) -> float | None:
    """Average Jaccard similarity over all run pairs, or None with fewer than two runs."""
    pairs = list(combinations(sets, 2))
    if not pairs:
        return None
    return round(sum(_jaccard(a, b) for a, b in pairs) / len(pairs), 4)


def _mean_deepeval_score(result: SystemEvalResult) -> float | None:
    """Average all DeepEval metric scores of one run."""
    scores = [m.score for m in result.deepeval.values() if m.score is not None]
    return sum(scores) / len(scores) if scores else None


def compute_case_variability(case_id: str, results: list[SystemEvalResult]) -> CaseVariability:
    """Summarize source, trial, and score stability across repeated runs of one case."""
    work_sets = [set(r.cited_works) for r in results]
    trial_sets = [set(r.trial_ids) for r in results]
    all_works = set().union(*work_sets)
    core_works = set.intersection(*work_sets) if work_sets else set()
    det_items = [r.deterministic for r in results if r.deterministic is not None]
    run_scores = [s for s in (_mean_deepeval_score(r) for r in results) if s is not None]
    findings = [r.findings_count for r in results]
    return CaseVariability(
        case_id=case_id,
        runs=len(results),
        mean_work_jaccard=_mean_pairwise_jaccard(work_sets),
        core_work_fraction=round(len(core_works) / len(all_works), 4) if all_works else None,
        unique_works=len(all_works),
        mean_trial_jaccard=(_mean_pairwise_jaccard(trial_sets) if any(trial_sets) else None),
        unique_trials=len(set().union(*trial_sets)),
        findings_min=min(findings, default=0),
        findings_max=max(findings, default=0),
        det_pass_rate=(
            round(sum(d.all_ok for d in det_items) / len(det_items), 4) if det_items else None
        ),
        deepeval_mean_std=(
            round(statistics.pstdev(run_scores), 4) if len(run_scores) >= 2 else None
        ),
    )


def summarize_variability(comparisons: list[CaseComparison]) -> list[CaseVariability]:
    """Group adaptive results by case and compute variability for cases run more than once."""
    by_case: dict[str, list[SystemEvalResult]] = {}
    for comp in comparisons:
        by_case.setdefault(comp.case.id, []).append(comp.adaptive)
    return [
        compute_case_variability(case_id, results)
        for case_id, results in by_case.items()
        if len(results) > 1
    ]


def print_variability_table(console: Console, rows: list[CaseVariability]) -> None:
    """Print per-case run-to-run variability of the adaptive agent."""
    if not rows:
        return

    def fmt(value: float | None) -> str:
        return f"{value:.2f}" if value is not None else "-"

    table = Table(title="Run-to-Run Variability (adaptive)", show_header=True, expand=True)
    for column in (
        "Case",
        "Runs",
        "Source Jaccard",
        "Core sources",
        "Unique sources",
        "Trial Jaccard",
        "Unique trials",
        "Findings",
        "Det pass",
        "DeepEval std",
    ):
        table.add_column(column, justify="left" if column == "Case" else "right")
    for row in rows:
        table.add_row(
            row.case_id,
            str(row.runs),
            fmt(row.mean_work_jaccard),
            fmt(row.core_work_fraction),
            str(row.unique_works),
            fmt(row.mean_trial_jaccard),
            str(row.unique_trials),
            f"{row.findings_min}-{row.findings_max}",
            fmt(row.det_pass_rate),
            fmt(row.deepeval_mean_std),
        )
    console.print(table)
