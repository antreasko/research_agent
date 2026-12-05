"""Aggregation, Rich table rendering, and JSON persistence for evaluation runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from evals.metrics import CaseComparison, SystemEvalResult
from evals.variability import CaseVariability
from research_agent.config import Settings

METRIC_KEYS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy",
    "factual_accuracy",
)

SUMMARY_ROWS: tuple[tuple[str, str], ...] = (
    ("citation_validity_pass_rate", "Citation validity == 1.0"),
    ("no_uncited_findings_pass_rate", "Zero uncited findings"),
    ("avg_claim_support_rate", "Claim support rate (quote-verified)"),
    ("all_claims_supported_pass_rate", "All findings quote-supported"),
    ("no_duplicate_citations_pass_rate", "Zero duplicate cited works"),
    ("no_internal_source_ids_pass_rate", "Zero leaked internal IDs (S1..Sn)"),
    ("no_raw_urls_summary_pass_rate", "Zero raw URLs in summary"),
    ("abstention_match_rate", "Abstention accuracy"),
    ("avg_authoritative_source_ratio", "Authoritative source ratio"),
    ("avg_faithfulness", "DeepEval: Faithfulness (>=0.8)"),
    ("avg_answer_relevancy", "DeepEval: Answer Relevancy (>=0.8)"),
    ("avg_contextual_precision", "DeepEval: Contextual Precision (>=0.8)"),
    ("avg_contextual_recall", "DeepEval: Contextual Recall (>=0.8)"),
    ("avg_contextual_relevancy", "DeepEval: Contextual Relevancy (>=0.75)"),
    ("avg_factual_accuracy", "DeepEval: Factual & Guardrails (>=0.8)"),
    ("avg_latency_ms", "Avg Latency (ms)"),
    ("avg_tavily_credits", "Avg Tavily Credits"),
    ("avg_total_tokens", "Avg Total Tokens"),
)


def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


DET_BOOL_FIELDS: tuple[tuple[str, str], ...] = (
    ("citation_validity_pass_rate", "citation_validity_ok"),
    ("no_uncited_findings_pass_rate", "no_uncited_findings_ok"),
    ("all_claims_supported_pass_rate", "all_claims_supported_ok"),
    ("no_duplicate_citations_pass_rate", "no_duplicate_citations_ok"),
    ("no_internal_source_ids_pass_rate", "no_internal_source_ids_ok"),
    ("no_raw_urls_summary_pass_rate", "no_raw_urls_in_summary_ok"),
    ("abstention_match_rate", "abstention_match_ok"),
)


def _aggregate_system(results: list[SystemEvalResult]) -> dict[str, Any]:
    """Compute aggregate deterministic, DeepEval, and telemetry metrics for one system."""
    det_items = [r.deterministic for r in results if r.deterministic is not None]
    summary: dict[str, Any] = {
        "cases": len(results),
        "avg_latency_ms": _avg([r.latency_ms for r in results]),
        "avg_tavily_credits": _avg([float(r.tavily_credits) for r in results]),
        "avg_total_tokens": _avg([float(r.total_tokens) for r in results]),
        "raw_url_free_rate": _avg([0.0 if r.has_raw_urls_in_output else 1.0 for r in results]),
    }
    if det_items:
        for summary_key, attr in DET_BOOL_FIELDS:
            summary[summary_key] = _avg([float(getattr(d, attr)) for d in det_items])
        summary["avg_claim_support_rate"] = _avg([d.claim_support_rate for d in det_items])
        summary["avg_authoritative_source_ratio"] = _avg(
            [d.authoritative_source_ratio for d in det_items]
        )
    for key in METRIC_KEYS:
        summary[f"avg_{key}"] = _avg([r.deepeval[key].score for r in results if key in r.deepeval])
    return summary


def summarize_comparisons(comparisons: list[CaseComparison]) -> dict[str, Any]:
    """Compute aggregate averages for adaptive and baseline runs."""
    adaptive_results = [c.adaptive for c in comparisons]
    baseline_results = [c.baseline for c in comparisons if c.baseline is not None]
    return {
        "adaptive": _aggregate_system(adaptive_results),
        "baseline": _aggregate_system(baseline_results) if baseline_results else None,
    }


def _det_status(result: SystemEvalResult) -> str:
    det = result.deterministic
    if det is None:
        return "n/a"
    return "PASS" if det.all_ok else "FAIL"


def _fmt_score(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def print_per_case_table(console: Console, comparisons: list[CaseComparison]) -> None:
    """Print per-case deterministic and DeepEval scores for adaptive and baseline runs."""
    table = Table(title="Per-Case Evaluation Metrics", show_header=True, expand=True)
    table.add_column("Case", no_wrap=True)
    table.add_column("System", no_wrap=True)
    table.add_column("Det OK", justify="center")
    for key in METRIC_KEYS:
        table.add_column(key.replace("_", "\n"), justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Credits", justify="right")

    repeated = any(comp.repeat > 1 for comp in comparisons)
    for comp in comparisons:
        case_label = f"{comp.case.id} #{comp.repeat}" if repeated else comp.case.id
        rows = [comp.adaptive] + ([comp.baseline] if comp.baseline else [])
        for res in rows:
            scores = [
                _fmt_score(res.deepeval[k].score if k in res.deepeval else None)
                for k in METRIC_KEYS
            ]
            table.add_row(
                case_label,
                res.system,
                _det_status(res),
                *scores,
                f"{res.latency_ms / 1000:.1f}s",
                str(res.tavily_credits),
            )
    console.print(table)


def print_aggregate_table(console: Console, summary: dict[str, Any]) -> None:
    """Print aggregate Adaptive vs. Baseline metric comparison table."""
    table = Table(title="Aggregate Comparison (Adaptive vs. Baseline)", show_header=True)
    table.add_column("Metric")
    table.add_column("Adaptive", justify="right")
    table.add_column("Baseline", justify="right")

    ad = summary["adaptive"]
    bl = summary.get("baseline") or {}
    for metric_name, label in SUMMARY_ROWS:
        ad_v = ad.get(metric_name)
        bl_v = bl.get(metric_name) if bl else None
        table.add_row(
            label,
            f"{ad_v:.3f}" if isinstance(ad_v, float) else "-",
            f"{bl_v:.3f}" if isinstance(bl_v, float) else "-",
        )
    console.print(table)


def save_results_json(
    comparisons: list[CaseComparison],
    summary: dict[str, Any],
    *,
    output_dir: Path,
    settings: Settings,
    variability: list[CaseVariability] | None = None,
) -> Path:
    """Persist raw evaluation outputs, scores, summary, and variability JSON to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "models": {
            "planner": settings.anthropic_planner_model,
            "synthesis": settings.anthropic_synthesis_model,
            "eval_judge": settings.anthropic_eval_model,
        },
        "default_budget": settings.default_budget().model_dump(),
        "summary": summary,
        "variability": [v.model_dump() for v in variability or []],
        "cases": [c.model_dump() for c in comparisons],
    }
    timestamped = output_dir / f"eval_{stamp}.json"
    latest = output_dir / "latest.json"
    serialized = json.dumps(payload, indent=2)
    timestamped.write_text(serialized, encoding="utf-8")
    latest.write_text(serialized, encoding="utf-8")
    return timestamped
