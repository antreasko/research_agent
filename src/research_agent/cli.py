"""Typer + Rich streaming CLI for the scientific research agent."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Annotated, Any

import structlog
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from research_agent.config import DomainProfile, ExecutionBudget, Settings, load_profile
from research_agent.graph.state import ResearchOutput
from research_agent.models import DomainMode, EvidenceItem, ExecutionMetrics, FinalResearchResponse
from research_agent.runner import ResearchRunner

app = typer.Typer(
    add_completion=False,
    help="Adaptive, citation-verified scientific research agent (LangGraph + Claude + Tavily).",
)
console = Console()
err_console = Console(stderr=True)

STRENGTH_STYLE: dict[str, str] = {
    "established": "bold green",
    "emerging": "bold cyan",
    "preliminary": "bold yellow",
    "conflicting": "bold magenta",
}

SUPPORT_LABELS: dict[str, str] = {
    "supported": "[green]VERIFIED[/green]",
    "partially_supported": "[yellow]PARTIAL[/yellow]",
    "unsupported": "[bold red]UNSUPPORTED[/bold red]",
    "caution": "[bold yellow]CAUTION[/bold yellow]",
    "unchecked": "[dim]UNCHECKED[/dim]",
}


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.WARNING), format="%(message)s"
    )
    # httpx logs every request URL at INFO, which would expose the private API gateway endpoint.
    # The Anthropic SDK uses the httpx2 fork, which logs under its own name.
    for noisy_logger in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.WARNING)
        ),
    )


def _create_runner(settings: Settings) -> ResearchRunner:
    """Isolated factory so CLI tests can swap in a mocked ResearchRunner."""
    return ResearchRunner(settings=settings)


def _render_progress_event(event: str, payload: dict[str, Any]) -> None:
    if event == "plan_ready":
        lines = [f"[bold]Objective:[/bold] {payload.get('objective', '')}"]
        lines.extend(f"  {i}. {q}" for i, q in enumerate(payload.get("queries", []), start=1))
        console.print(Panel("\n".join(lines), title="Research Plan", border_style="blue"))
    elif event == "search_started":
        it, count = payload.get("iteration", 1), len(payload.get("queries", []))
        console.print(f"[dim]→ Iteration {it}: executing {count} Tavily search(es)...[/dim]")
    elif event == "search_complete":
        console.print(
            f"[dim]  ✓ Retrieved {payload.get('hits', 0)} hit(s) "
            f"(credits: {payload.get('credits_used', 0)}, cache hits: {payload.get('cache_hits', 0)})[/dim]"
        )
    elif event == "evidence_curated":
        console.print(
            f"[dim]  ✓ Curated {payload.get('ranked_count', 0)} ranked source(s) "
            f"from {payload.get('total_unique_sources', 0)} unique URL(s) "
            f"({payload.get('trusted_count', 0)} trusted)[/dim]"
        )
    elif event == "extract_started":
        urls = payload.get("urls", [])
        console.print(
            f"[dim]→ Extracting deeper excerpts from {len(urls)} primary source(s)...[/dim]"
        )
    elif event == "extract_complete":
        console.print(
            f"[dim]  ✓ Extracted {payload.get('extracted_count', 0)} source(s) "
            f"(credits: {payload.get('credits_used', 0)})[/dim]"
        )
    elif event == "assessment_complete":
        if payload.get("skipped_llm_due_to_budget"):
            reason = payload.get("stop_reason") or "Search budget reached — writing answer."
            console.print(f"[dim]  • {reason}[/dim]")
        else:
            status = "sufficient" if payload.get("is_sufficient") else "gaps detected"
            score = payload.get("coverage_score", 0.0)
            console.print(f"[dim]  ✓ Evidence assessment: {status} (coverage: {score:.0%})[/dim]")
    elif event == "refining_search" and payload.get("follow_up_queries"):
        qs = " | ".join(payload["follow_up_queries"])
        console.print(f"[yellow]→ Refining search with follow-up query(s):[/yellow] {qs}")
    elif event == "synthesis_complete":
        console.print(
            f"[dim]  ✓ Draft synthesized ({payload.get('findings', 0)} findings) — validating citations...[/dim]"
        )


def _render_findings_table(response: FinalResearchResponse) -> None:
    if not response.findings:
        return
    table = Table(title="Key Findings", show_header=True, header_style="bold cyan", expand=True)
    table.add_column("Strength", width=13, no_wrap=True)
    table.add_column("Claim", ratio=4)
    table.add_column("Support", width=12, no_wrap=True)
    table.add_column("Citations", width=14)

    for finding in response.findings:
        badge = Text(
            finding.evidence_strength.upper(),
            style=STRENGTH_STYLE.get(finding.evidence_strength, "white"),
        )
        cite_str = (
            ", ".join(f"[{n}]" for n in finding.citation_numbers)
            if finding.citation_numbers
            else "[red]uncited[/red]"
        )
        notes = [finding.strength_note] if finding.strength_note else []
        if finding.grounding_status in ("unsupported", "caution") and finding.grounding_note:
            notes.append(finding.grounding_note)
        claim_display = finding.claim + "".join(
            f"\n[dim yellow]Note: {note}[/dim yellow]" for note in notes
        )
        table.add_row(
            badge,
            claim_display,
            SUPPORT_LABELS.get(finding.grounding_status, finding.grounding_status),
            cite_str,
        )
    console.print(table)


def _render_references_and_evidence(
    response: FinalResearchResponse,
    evidence: list[EvidenceItem],
    *,
    show_evidence: bool,
) -> None:
    if response.citations:
        ref_lines = [
            f"[bold][{c.number}][/bold] {c.title} — [cyan]{c.domain}[/cyan]"
            f"{f' ({c.published_date})' if c.published_date else ''}"
            f"{' [trusted]' if c.is_trusted_domain else ''}\n    [dim]{c.url}[/dim]"
            for c in response.citations
        ]
        console.print(Panel("\n".join(ref_lines), title="Verified References", border_style="cyan"))

    if show_evidence and evidence:
        ev_table = Table(title="Ranked Evidence Pool", show_header=True, expand=True)
        for col, kwargs in (
            ("ID", {"width": 5}),
            ("Score", {"width": 7}),
            ("Domain", {"width": 24}),
            ("Date", {"width": 12}),
            ("Excerpt", {"ratio": 3}),
        ):
            ev_table.add_column(col, **kwargs)
        for item in evidence:
            ev_table.add_row(
                item.source_id,
                f"{item.composite_score:.2f}",
                item.domain,
                (item.published_date or "unknown")[:12],
                item.primary_excerpt(max_chars=180),
            )
        console.print(ev_table)


def _render_metrics_panel(response: FinalResearchResponse, metrics: ExecutionMetrics) -> None:
    report = response.validation_report
    tu = metrics.token_usage
    metrics_line = (
        f"Latency: [bold]{metrics.total_latency_ms / 1000:.2f}s[/bold] | "
        f"Iterations: [bold]{metrics.iterations}[/bold] | "
        f"Searches: [bold]{metrics.search_calls}[/bold] (cache: {metrics.cache_hits}) | "
        f"Extracts: [bold]{metrics.extract_calls}[/bold] | "
        f"Tavily credits: [bold]{metrics.tavily_credits}[/bold]\n"
        f"Tokens: [bold]{tu.total_tokens:,}[/bold] "
        f"(in: {tu.input_tokens:,}, out: {tu.output_tokens:,}, "
        f"cache_read: {tu.cache_read_input_tokens:,}, cache_write: {tu.cache_creation_input_tokens:,}) | "
        f"Citation validity: [bold]{report.citation_validity_rate:.0%}[/bold] | "
        f"Claim support: [bold]{report.claim_support_rate:.0%}[/bold] | "
        f"Authority ratio: [bold]{report.authoritative_source_ratio:.0%}[/bold]"
    )
    if metrics.trace_url:
        metrics_line += f"\nTrace: [link={metrics.trace_url}]{metrics.trace_url}[/link]"
    console.print(Panel(metrics_line, title="Execution Metrics", border_style="dim"))


def _render_response(
    response: FinalResearchResponse,
    evidence: list[EvidenceItem],
    metrics: ExecutionMetrics,
    warnings: list[str],
    *,
    show_evidence: bool,
) -> None:
    console.print()
    if response.insufficient_evidence:
        reason = (
            response.abstention_reason or "Insufficient supporting evidence in retrieved sources."
        )
        console.print(
            Panel(
                f"[bold yellow]Insufficient Evidence / Abstention[/bold yellow]\n\n{reason}",
                border_style="yellow",
            )
        )

    console.print(
        Panel(
            Markdown(response.executive_summary_markdown),
            title="Executive Summary",
            border_style="green",
        )
    )
    _render_findings_table(response)
    if response.conflicts_and_limitations:
        lim_lines = "\n".join(f"- {item}" for item in response.conflicts_and_limitations)
        console.print(
            Panel(Markdown(lim_lines), title="Conflicts & Limitations", border_style="magenta")
        )
    _render_references_and_evidence(response, evidence, show_evidence=show_evidence)
    if warnings:
        console.print(
            Panel("\n".join(f"- {w}" for w in warnings), title="Warnings", border_style="yellow")
        )
    _render_metrics_panel(response, metrics)


async def _run_streaming(
    runner: ResearchRunner,
    question: str,
    *,
    profile: DomainProfile,
    budget: ExecutionBudget,
    json_output: bool,
) -> ResearchOutput:
    accumulated: dict[str, Any] = {
        "plan_summary": "",
        "research_plan": None,
        "response": None,
        "evidence": [],
        "executed_queries": [],
        "metrics": ExecutionMetrics(),
        "warnings": [],
    }
    async for part in runner.astream(question, profile=profile, budget=budget):
        kind, data = part.get("type"), part.get("data")
        if kind == "custom" and isinstance(data, dict) and not json_output:
            _render_progress_event(str(data.get("event", "")), data)
        elif kind == "updates" and isinstance(data, dict):
            for node_update in data.values():
                if isinstance(node_update, dict):
                    accumulated.update({k: node_update[k] for k in accumulated if k in node_update})
    return accumulated  # type: ignore[return-value]


def _resolve_run_config(
    *,
    profile_name: str,
    domain_mode: DomainMode | None,
    max_iterations: int | None,
    max_credits: int | None,
    timeout_seconds: float | None,
    planner_model: str | None,
    synthesis_model: str | None,
    json_output: bool,
) -> tuple[Settings, DomainProfile, ExecutionBudget]:
    settings = Settings()
    _configure_logging("ERROR" if json_output else settings.log_level)

    overrides: dict[str, Any] = {}
    if planner_model:
        overrides["anthropic_planner_model"] = planner_model
    if synthesis_model:
        overrides["anthropic_synthesis_model"] = synthesis_model
    if overrides:
        settings = settings.model_copy(update=overrides)

    try:
        profile = load_profile(profile_name)
    except (FileNotFoundError, ValueError) as exc:
        err_console.print(f"[bold red]Profile error:[/bold red] {exc}")
        raise typer.Exit(code=2) from None

    if domain_mode == "open":
        profile = profile.model_copy(update={"trusted_domains": []})
    elif domain_mode is not None:
        profile = profile.model_copy(update={"default_domain_mode": domain_mode})

    budget_updates: dict[str, Any] = {}
    if max_iterations is not None:
        budget_updates["max_iterations"] = max_iterations
    if max_credits is not None:
        budget_updates["max_tavily_credits"] = max_credits
    if timeout_seconds is not None:
        if timeout_seconds <= 0:
            err_console.print("[bold red]--timeout must be greater than 0 seconds.[/bold red]")
            raise typer.Exit(code=2)
        budget_updates["timeout_seconds"] = timeout_seconds

    budget = settings.default_budget()
    if budget_updates:
        budget = budget.model_copy(update=budget_updates)
    return settings, profile, budget


def _emit_output(output: ResearchOutput, *, json_output: bool, show_evidence: bool) -> None:
    if json_output:
        serializable = {
            "plan_summary": output["plan_summary"],
            "research_plan": (
                output["research_plan"].model_dump() if output["research_plan"] else None
            ),
            "response": output["response"].model_dump() if output["response"] else None,
            "evidence": [e.model_dump() for e in output["evidence"]],
            "executed_queries": [q.model_dump() for q in output["executed_queries"]],
            "metrics": output["metrics"].model_dump(),
            "warnings": output["warnings"],
        }
        typer.echo(json.dumps(serializable, indent=2))
        return

    if output["response"] is None:
        err_console.print("[bold red]No response produced by workflow.[/bold red]")
        raise typer.Exit(code=1)

    _render_response(
        output["response"],
        output["evidence"],
        output["metrics"],
        output["warnings"],
        show_evidence=show_evidence,
    )


def _execute_cli_run(
    runner: ResearchRunner,
    question_text: str,
    *,
    profile: DomainProfile,
    budget: ExecutionBudget,
    json_output: bool,
) -> ResearchOutput:
    if not json_output:
        console.print(
            Panel.fit(
                f"{question_text}\n[dim]Profile: {profile.display_name} | "
                f"Results/query: {budget.max_results_per_query} | "
                f"Timeout: {budget.timeout_seconds:.0f}s[/dim]",
                title="Research Question",
                border_style="cyan",
            )
        )
    try:
        return asyncio.run(
            asyncio.wait_for(
                _run_streaming(
                    runner, question_text, profile=profile, budget=budget, json_output=json_output
                ),
                timeout=budget.timeout_seconds,
            )
        )
    except TimeoutError:
        err_console.print(
            f"\n[bold red]Research run timed out after {budget.timeout_seconds:.0f} seconds.[/bold red]"
        )
        raise typer.Exit(code=124) from None
    except KeyboardInterrupt:
        err_console.print("\n[red]Interrupted.[/red]")
        raise typer.Exit(code=130) from None
    except Exception as exc:
        err_console.print(f"\n[bold red]Research run failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from None


@app.command()
def main(
    question: Annotated[list[str], typer.Argument(help="Research question to investigate.")],
    profile_name: Annotated[
        str, typer.Option("--profile", "-p", help="Domain profile YAML name (pharma, general).")
    ] = "pharma",
    domain_mode: Annotated[
        DomainMode | None,
        typer.Option("--domain-mode", help="Override domain policy: prefer, restrict, or open."),
    ] = None,
    max_iterations: Annotated[
        int | None, typer.Option("--max-iterations", help="Override maximum search iterations.")
    ] = None,
    max_credits: Annotated[
        int | None, typer.Option("--max-credits", help="Override maximum Tavily API credit budget.")
    ] = None,
    timeout_seconds: Annotated[
        float | None,
        typer.Option(
            "--timeout", help="Hard CLI execution timeout in seconds (default: 300s / 5m)."
        ),
    ] = None,
    planner_model: Annotated[
        str | None,
        typer.Option("--planner-model", help="Override Anthropic model for planning & assessment."),
    ] = None,
    synthesis_model: Annotated[
        str | None,
        typer.Option("--synthesis-model", help="Override Anthropic model for final synthesis."),
    ] = None,
    show_evidence: Annotated[
        bool, typer.Option("--show-evidence", help="Display the full ranked evidence table.")
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit structured JSON output instead of Rich formatting.")
    ] = False,
) -> None:
    """Run an end-to-end citation-verified scientific research workflow."""
    question_text = " ".join(question).strip()
    if not question_text:
        err_console.print("[bold red]Please provide a non-empty research question.[/bold red]")
        raise typer.Exit(code=2)

    settings, profile, budget = _resolve_run_config(
        profile_name=profile_name,
        domain_mode=domain_mode,
        max_iterations=max_iterations,
        max_credits=max_credits,
        timeout_seconds=timeout_seconds,
        planner_model=planner_model,
        synthesis_model=synthesis_model,
        json_output=json_output,
    )
    try:
        runner = _create_runner(settings)
    except ValueError as exc:
        err_console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    output = _execute_cli_run(
        runner, question_text, profile=profile, budget=budget, json_output=json_output
    )
    _emit_output(output, json_output=json_output, show_evidence=show_evidence)


if __name__ == "__main__":
    app()
