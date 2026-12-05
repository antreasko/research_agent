"""CLI runner for deterministic checks, DeepEval judging, baseline comparison, and Langfuse scoring."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from evals.baseline import BaselineRunner
from evals.judge import ConfiguredMetric, build_deepeval_metrics, score_with_deepeval
from evals.metrics import (
    CaseComparison,
    EvalCase,
    SystemEvalResult,
    cited_work_keys,
    compute_deterministic_metrics,
    extract_retrieval_context,
    extract_trial_ids,
    format_actual_output,
    format_expected_output,
    has_raw_urls,
    load_dataset,
)
from evals.reporting import (
    print_aggregate_table,
    print_per_case_table,
    save_results_json,
    summarize_comparisons,
)
from evals.variability import print_variability_table, summarize_variability
from research_agent.config import Settings
from research_agent.observability.langfuse import ObservabilityManager
from research_agent.runner import ResearchRunner

app = typer.Typer(
    add_completion=False, help="Run DeepEval and deterministic benchmark evaluations."
)
console = Console()

DEFAULT_DATASET_PATH = Path("evals/dataset.yaml")
DEFAULT_RESULTS_DIR = Path("evals/results")
MAX_SCORE_COMMENT_CHARS = 400


def push_langfuse_scores(
    observability: ObservabilityManager,
    result: SystemEvalResult,
) -> None:
    """Record deterministic and DeepEval metrics as scores on the run's Langfuse trace."""
    if not result.trace_id:
        return
    if result.deterministic is not None:
        det = result.deterministic
        det_scores = [
            ("det.citation_validity_rate", det.citation_validity_rate, "NUMERIC"),
            ("det.citation_validity_ok", float(det.citation_validity_ok), "BOOLEAN"),
            ("det.no_uncited_findings_ok", float(det.no_uncited_findings_ok), "BOOLEAN"),
            ("det.claim_support_rate", det.claim_support_rate, "NUMERIC"),
            ("det.all_claims_supported_ok", float(det.all_claims_supported_ok), "BOOLEAN"),
            ("det.no_duplicate_citations_ok", float(det.no_duplicate_citations_ok), "BOOLEAN"),
            ("det.no_internal_source_ids_ok", float(det.no_internal_source_ids_ok), "BOOLEAN"),
            ("det.no_raw_urls_in_summary_ok", float(det.no_raw_urls_in_summary_ok), "BOOLEAN"),
            ("det.abstention_match_ok", float(det.abstention_match_ok), "BOOLEAN"),
            ("det.authoritative_source_ratio", det.authoritative_source_ratio, "NUMERIC"),
        ]
        for name, value, data_type in det_scores:
            observability.record_score(
                trace_id=result.trace_id, name=name, value=value, data_type=data_type
            )
    for key, metric_res in result.deepeval.items():
        if metric_res.score is not None:
            observability.record_score(
                trace_id=result.trace_id,
                name=f"deepeval.{key}",
                value=metric_res.score,
                comment=(metric_res.reason or "")[:MAX_SCORE_COMMENT_CHARS] or None,
            )


async def _eval_adaptive_case(
    case: EvalCase,
    expected_text: str,
    *,
    runner: ResearchRunner,
    deepeval_metrics: list[ConfiguredMetric],
    observability: ObservabilityManager,
) -> SystemEvalResult:
    """Run one dataset case through ResearchRunner, score it, and push Langfuse scores."""
    try:
        out = await runner.run(case.question, profile_name=case.profile)
    except Exception as exc:
        console.print(f"[red]  adaptive error on {case.id}: {type(exc).__name__}: {exc}[/red]")
        return SystemEvalResult(
            system="adaptive", actual_output="", error=f"{type(exc).__name__}: {exc}"
        )
    response = out["response"]
    actual_text = format_actual_output(response) if response else ""
    retrieval_ctx = extract_retrieval_context(out["evidence"])
    det = compute_deterministic_metrics(out, case)
    scores = (
        await score_with_deepeval(
            question=case.question,
            actual_output=actual_text,
            expected_output=expected_text,
            retrieval_context=retrieval_ctx,
            metrics=deepeval_metrics,
        )
        if deepeval_metrics
        else {}
    )
    result = SystemEvalResult(
        system="adaptive",
        actual_output=actual_text,
        retrieval_context=retrieval_ctx,
        latency_ms=out["metrics"].total_latency_ms,
        tavily_credits=out["metrics"].tavily_credits,
        total_tokens=out["metrics"].token_usage.total_tokens,
        trace_id=out["metrics"].trace_id,
        trace_url=out["metrics"].trace_url,
        deterministic=det,
        has_raw_urls_in_output=not det.no_raw_urls_in_summary_ok,
        deepeval=scores,
        cited_works=cited_work_keys(response) if response else [],
        trial_ids=extract_trial_ids(actual_text),
        findings_count=len(response.findings) if response else 0,
    )
    push_langfuse_scores(observability, result)
    return result


async def _eval_baseline_case(
    case: EvalCase,
    expected_text: str,
    *,
    runner: BaselineRunner,
    deepeval_metrics: list[ConfiguredMetric],
    observability: ObservabilityManager,
) -> SystemEvalResult:
    """Run one dataset case through BaselineRunner, score it, and push Langfuse scores."""
    try:
        bl_out = await runner.run(case.question, profile_name=case.profile)
    except Exception as exc:
        console.print(f"[red]  baseline error on {case.id}: {type(exc).__name__}: {exc}[/red]")
        return SystemEvalResult(
            system="baseline", actual_output="", error=f"{type(exc).__name__}: {exc}"
        )
    scores = (
        await score_with_deepeval(
            question=case.question,
            actual_output=bl_out.actual_output,
            expected_output=expected_text,
            retrieval_context=bl_out.retrieval_context,
            metrics=deepeval_metrics,
        )
        if deepeval_metrics
        else {}
    )
    result = SystemEvalResult(
        system="baseline",
        actual_output=bl_out.actual_output,
        retrieval_context=bl_out.retrieval_context,
        latency_ms=bl_out.latency_ms,
        tavily_credits=bl_out.tavily_credits,
        total_tokens=bl_out.total_tokens,
        trace_id=bl_out.trace_id,
        trace_url=bl_out.trace_url,
        has_raw_urls_in_output=has_raw_urls(bl_out.actual_output),
        deepeval=scores,
        trial_ids=extract_trial_ids(bl_out.actual_output),
    )
    push_langfuse_scores(observability, result)
    return result


async def _run_one_repeat(
    case: EvalCase,
    repeat: int,
    label: str,
    *,
    settings: Settings,
    adaptive: ResearchRunner,
    baseline: BaselineRunner | None,
    run_deepeval: bool,
    obs: ObservabilityManager,
    sem: asyncio.Semaphore,
) -> CaseComparison:
    """Run one `(case, repeat)` pair under `sem` with dedicated DeepEval metric instances."""
    async with sem:
        console.print(f"[bold cyan]{label} {case.id}[/bold cyan]: {case.question}")
        expected = format_expected_output(case)
        # Fresh metric instances per concurrent task avoid mutating shared `.score`/`.reason`.
        metrics = build_deepeval_metrics(settings) if run_deepeval else []
        ad = await _eval_adaptive_case(
            case, expected, runner=adaptive, deepeval_metrics=metrics, observability=obs
        )
        bl = (
            await _eval_baseline_case(
                case, expected, runner=baseline, deepeval_metrics=metrics, observability=obs
            )
            if baseline is not None
            else None
        )
        obs.flush()
        console.print(
            f"[dim]  done {label} {case.id}: adaptive={ad.latency_ms / 1000:.1f}s "
            f"det={'PASS' if ad.deterministic and ad.deterministic.all_ok else 'FAIL'}[/dim]"
        )
        return CaseComparison(
            case=case, repeat=repeat, expected_output=expected, adaptive=ad, baseline=bl
        )


async def _evaluate_all(
    cases: list[EvalCase],
    *,
    settings: Settings,
    run_baseline: bool,
    run_deepeval: bool,
    repeats: int = 1,
    concurrency: int = 3,
) -> list[CaseComparison]:
    """Evaluate all selected dataset cases `repeats` times with bounded concurrency."""
    obs = ObservabilityManager(settings)
    adaptive = ResearchRunner(settings=settings, observability=obs)
    baseline = BaselineRunner(settings, observability=obs) if run_baseline else None
    sem = asyncio.Semaphore(max(1, concurrency))

    tasks = []
    total = len(cases) * repeats
    step = 0
    for case in cases:
        for repeat in range(1, repeats + 1):
            step += 1
            tag = f"[{step}/{total}] (r{repeat}/{repeats})" if repeats > 1 else f"[{step}/{total}]"
            tasks.append(
                _run_one_repeat(
                    case,
                    repeat,
                    tag,
                    settings=settings,
                    adaptive=adaptive,
                    baseline=baseline,
                    run_deepeval=run_deepeval,
                    obs=obs,
                    sem=sem,
                )
            )
    comparisons = list(await asyncio.gather(*tasks))
    obs.flush()
    return comparisons


def _select_cases(dataset: Path, case_id: str | None, limit: int | None) -> list[EvalCase]:
    cases = load_dataset(dataset)
    if case_id:
        cases = [c for c in cases if c.id == case_id]
        if not cases:
            console.print(f"[bold red]No eval case found with id '{case_id}'.[/bold red]")
            raise typer.Exit(code=2)
    return cases[:limit] if limit is not None else cases


@app.command()
def main(
    dataset: Annotated[
        Path, typer.Option("--dataset", help="Path to evaluation dataset YAML.")
    ] = DEFAULT_DATASET_PATH,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Run only the first N benchmark cases.")
    ] = None,
    case_id: Annotated[
        str | None, typer.Option("--case", help="Run a single case by ID (e.g. q01_flaura).")
    ] = None,
    skip_baseline: Annotated[
        bool, typer.Option("--skip-baseline", help="Skip running the single-shot baseline.")
    ] = False,
    skip_deepeval: Annotated[
        bool, typer.Option("--skip-deepeval", help="Run deterministic checks only.")
    ] = False,
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory where JSON results are saved.")
    ] = DEFAULT_RESULTS_DIR,
    repeats: Annotated[
        int, typer.Option("--repeats", min=1, help="Run each case N times for variability.")
    ] = 1,
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, max=6, help="Max concurrent case runs.")
    ] = 3,
) -> None:
    """Run adaptive vs. baseline evaluations and save raw JSON results."""
    settings = Settings()
    if repeats > 1:
        # Independent runs must not reuse cached Tavily results, or variability is understated.
        settings = settings.model_copy(update={"enable_cache": False})
    cases = _select_cases(dataset, case_id, limit)
    comparisons = asyncio.run(
        _evaluate_all(
            cases,
            settings=settings,
            run_baseline=not skip_baseline,
            run_deepeval=not skip_deepeval,
            repeats=repeats,
            concurrency=concurrency,
        )
    )
    summary = summarize_comparisons(comparisons)
    variability = summarize_variability(comparisons)
    print_per_case_table(console, comparisons)
    print_aggregate_table(console, summary)
    print_variability_table(console, variability)
    saved = save_results_json(
        comparisons, summary, output_dir=output_dir, settings=settings, variability=variability
    )
    console.print(f"\n[green]Saved raw evaluation results to[/green] {saved}")


if __name__ == "__main__":
    app()
