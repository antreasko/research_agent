"""Minimal Streamlit UI for life sciences researchers (opt-in via `make ui` / `--extra ui`)."""

from __future__ import annotations

import asyncio
from typing import Any

import streamlit as st

from research_agent.config import (
    DEFAULT_PROFILES_DIR,
    DomainProfile,
    ExecutionBudget,
    Settings,
    load_profile,
)
from research_agent.graph.state import ResearchOutput
from research_agent.models import DomainMode, ExecutionMetrics, FinalResearchResponse
from research_agent.runner import ResearchRunner

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "What are the latest Phase II and Phase III clinical trials for non-small cell lung cancer?",
    "What recent clinical studies have investigated KRAS G12C inhibitors and their resistance mechanisms?",
    "What clinical evidence supports or challenges targeting TIGIT in solid tumors?",
)

STRENGTH_BADGE: dict[str, str] = {
    "established": ":green-badge[ESTABLISHED]",
    "emerging": ":blue-badge[EMERGING]",
    "preliminary": ":orange-badge[PRELIMINARY]",
    "conflicting": ":violet-badge[CONFLICTING]",
}

SUPPORT_BADGE: dict[str, str] = {
    "unsupported": " :red-badge[UNSUPPORTED]",
    "partially_supported": " :orange-badge[PARTIAL QUOTE]",
    "caution": " :orange-badge[CAUTION]",
}


def format_progress_line(event: str, payload: dict[str, Any]) -> str | None:
    """Translate a LangGraph custom stream event into a concise status line."""
    formatters = {
        "plan_ready": lambda p: (
            f"**Plan ready** ({len(p.get('queries', []))} queries): {p.get('objective', '')}"
        ),
        "search_started": lambda p: f"Iteration {p.get('iteration', 1)}: searching sources...",
        "search_complete": lambda p: (
            f"Retrieved **{p.get('hits', 0)}** hits "
            f"(credits: {p.get('credits_used', 0)}, cache: {p.get('cache_hits', 0)})"
        ),
        "evidence_curated": lambda p: (
            f"Curated **{p.get('ranked_count', 0)}** sources ({p.get('trusted_count', 0)} trusted)"
        ),
        "extract_started": lambda p: (
            f"Extracting passages from {len(p.get('urls', []))} source(s)..."
        ),
        "extract_complete": lambda p: f"Extracted **{p.get('extracted_count', 0)}** source(s)",
        "refining_search": lambda _: "Running targeted follow-up search for remaining gaps...",
        "synthesis_complete": lambda p: (
            f"Synthesized **{p.get('findings', 0)}** findings — verifying citations..."
        ),
        "validation_complete": lambda p: (
            f"Verified **{p.get('citations_count', 0)}** citations "
            f"({p.get('validity_rate', 1.0):.0%} grounded)"
        ),
    }
    if event == "assessment_complete":
        if payload.get("skipped_llm_due_to_budget"):
            return str(payload.get("stop_reason") or "Search budget reached — writing answer.")
        label = "sufficient" if payload.get("is_sufficient") else "refining for gaps"
        return f"Evidence check: **{label}** (coverage {payload.get('coverage_score', 0.0):.0%})"
    formatter = formatters.get(event)
    return formatter(payload) if formatter else None


async def _execute_with_progress(
    runner: ResearchRunner,
    question: str,
    *,
    profile: DomainProfile,
    budget: ExecutionBudget,
    status_box: Any,
) -> ResearchOutput:
    """Run the research graph and stream progress lines into a Streamlit status box."""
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
        if kind == "custom" and isinstance(data, dict):
            line = format_progress_line(str(data.get("event", "")), data)
            if line:
                status_box.write(line)
        elif kind == "updates" and isinstance(data, dict):
            for node_update in data.values():
                if isinstance(node_update, dict):
                    accumulated.update({k: node_update[k] for k in accumulated if k in node_update})
    return accumulated  # type: ignore[return-value]


def _render_sidebar(settings: Settings) -> tuple[DomainProfile, ExecutionBudget]:
    with st.sidebar:
        st.header("Research Settings")
        available = sorted(p.stem for p in DEFAULT_PROFILES_DIR.glob("*.yaml")) or ["pharma"]
        default_idx = available.index("pharma") if "pharma" in available else 0
        profile = load_profile(st.selectbox("Domain Profile", options=available, index=default_idx))
        domain_mode: DomainMode = st.radio(
            "Source Policy",
            options=["prefer", "restrict", "open"],
            index=0 if profile.default_domain_mode == "prefer" else 1,
            help="'prefer' prioritizes trusted scientific sources without risking empty results.",
        )
        profile = (
            profile.model_copy(update={"trusted_domains": []})
            if domain_mode == "open"
            else profile.model_copy(update={"default_domain_mode": domain_mode})
        )
        base = settings.default_budget()
        budget = base.model_copy(
            update={
                "max_iterations": st.slider("Max Search Iterations", 1, 3, base.max_iterations),
                "max_tavily_credits": st.slider(
                    "Max Tavily Credits", 2, 20, base.max_tavily_credits
                ),
            }
        )
        st.caption(
            f"Models: `{settings.anthropic_planner_model}` (plan) / "
            f"`{settings.anthropic_synthesis_model}` (synthesis)"
        )
    return profile, budget


def _render_metrics_bar(metrics: ExecutionMetrics, response: FinalResearchResponse) -> None:
    report = response.validation_report
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latency", f"{metrics.total_latency_ms / 1000:.1f}s")
    col2.metric("Tavily Credits", f"{metrics.tavily_credits} ({metrics.search_calls} searches)")
    col3.metric(
        "Claim Support",
        f"{report.claim_support_rate:.0%}",
        delta=f"{report.citation_validity_rate:.0%} valid · {report.authoritative_source_ratio:.0%} trusted",
    )
    tu = metrics.token_usage
    col4.metric(
        "Tokens",
        f"{tu.total_tokens:,}",
        delta=f"{tu.cache_read_input_tokens:,} cached" if tu.cache_read_input_tokens else None,
    )
    if metrics.trace_url:
        st.markdown(f"[Inspect full execution trace]({metrics.trace_url})")


def _render_findings_and_references(response: FinalResearchResponse) -> None:
    if response.findings:
        st.subheader("Key Findings")
        for finding in response.findings:
            badge = STRENGTH_BADGE.get(finding.evidence_strength, finding.evidence_strength.upper())
            support_tag = SUPPORT_BADGE.get(finding.grounding_status, "")
            links = finding.citation_links_markdown or "_uncited_"
            st.markdown(f"- {badge}{support_tag} {finding.claim} {links}")
            if finding.grounding_status in ("unsupported", "caution") and finding.grounding_note:
                st.caption(f"Note: {finding.grounding_note}")
    if response.conflicts_and_limitations:
        st.subheader("Conflicts & Limitations")
        for item in response.conflicts_and_limitations:
            st.markdown(f"- {item}")
    st.subheader(f"Verified References ({len(response.citations)})")
    for cite in response.citations:
        tier = "Trusted Source" if cite.is_trusted_domain else "General Web"
        date_str = cite.published_date or "Date not reported"
        with st.expander(f"[{cite.number}] {cite.title} — {cite.domain} ({date_str})"):
            st.markdown(f"**Source:** [{cite.url}]({cite.url})  |  **Tier:** {tier}")
            st.caption(cite.excerpt)


def _render_result(output: ResearchOutput) -> None:
    response = output["response"]
    if response is None:
        st.error("No response was produced.")
        return

    _render_metrics_bar(output["metrics"], response)
    if response.insufficient_evidence:
        st.warning(f"**Insufficient Evidence:** {response.abstention_reason or 'Not supported.'}")

    if output["research_plan"] is not None:
        plan = output["research_plan"]
        with st.expander("Research Plan & Executed Searches"):
            st.markdown(f"**Objective:** {plan.objective}")
            for q in output["executed_queries"]:
                tag = "cached" if q.cached else f"{q.credits_used} credit(s)"
                st.markdown(
                    f"- `{q.operation}` ({q.search_depth}): {q.query} — {q.result_count}, {tag}"
                )

    st.subheader("Executive Summary")
    st.markdown(response.executive_summary_markdown)
    _render_findings_and_references(response)
    if output["warnings"]:
        with st.expander(f"Warnings ({len(output['warnings'])})"):
            for warn in output["warnings"]:
                st.warning(warn)


def _run_query(
    question: str, *, settings: Settings, profile: DomainProfile, budget: ExecutionBudget
) -> None:
    try:
        runner = ResearchRunner(settings=settings)
    except ValueError as exc:
        st.error(str(exc))
        return

    with st.status("Running scientific research workflow...", expanded=True) as status_box:
        try:
            output = asyncio.run(
                asyncio.wait_for(
                    _execute_with_progress(
                        runner, question, profile=profile, budget=budget, status_box=status_box
                    ),
                    timeout=budget.timeout_seconds,
                )
            )
            status_box.update(label="Research complete", state="complete", expanded=False)
            st.session_state["last_output"] = output
        except TimeoutError:
            status_box.update(label="Timed out", state="error", expanded=True)
            st.error(f"Research run timed out after {budget.timeout_seconds:.0f} seconds.")
        except Exception as exc:
            status_box.update(label="Run failed", state="error", expanded=True)
            st.error(f"Research run failed: {exc}")


def main() -> None:
    """Entry point for the Streamlit research workbench."""
    st.set_page_config(page_title="Scientific Research Agent", layout="wide")
    st.title("Scientific Research Agent")
    settings = Settings()
    profile, budget = _render_sidebar(settings)

    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for idx, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[idx].button(example, key=f"example_{idx}", use_container_width=True):
            st.session_state["question_input"] = example

    with st.form("research_form", clear_on_submit=False):
        question = st.text_area("Research Question", key="question_input", height=90)
        submitted = st.form_submit_button("Run Research", type="primary")

    if submitted and question.strip():
        _run_query(question.strip(), settings=settings, profile=profile, budget=budget)
    if "last_output" in st.session_state:
        st.divider()
        _render_result(st.session_state["last_output"])


if __name__ == "__main__":
    main()
