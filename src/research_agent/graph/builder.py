"""Assemble and compile the adaptive LangGraph research StateGraph."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from research_agent.graph.nodes import ResearchNodes, should_extract, should_refine
from research_agent.graph.state import ResearchInput, ResearchOutput, ResearchState
from research_agent.providers.anthropic import LLMProvider
from research_agent.providers.tavily import SearchProvider


def build_research_graph(
    *,
    llm: LLMProvider,
    search: SearchProvider,
) -> Any:
    """Build and compile the adaptive scientific research StateGraph."""
    nodes = ResearchNodes(llm=llm, search=search)

    builder = StateGraph(
        ResearchState,
        input_schema=ResearchInput,
        output_schema=ResearchOutput,
    )

    builder.add_node("plan_research", nodes.plan_research)
    builder.add_node("execute_searches", nodes.execute_searches)
    builder.add_node("curate_evidence", nodes.curate_evidence)
    builder.add_node("extract_sources", nodes.extract_sources)
    builder.add_node("assess_evidence", nodes.assess_evidence)
    builder.add_node("refine_queries", nodes.refine_queries)
    builder.add_node("synthesize_answer", nodes.synthesize_answer)
    builder.add_node("validate_citations", nodes.validate_citations)

    builder.add_edge(START, "plan_research")
    builder.add_edge("plan_research", "execute_searches")
    builder.add_edge("execute_searches", "curate_evidence")
    builder.add_conditional_edges(
        "curate_evidence",
        should_extract,
        {
            "extract_sources": "extract_sources",
            "assess_evidence": "assess_evidence",
        },
    )
    builder.add_edge("extract_sources", "assess_evidence")
    builder.add_conditional_edges(
        "assess_evidence",
        should_refine,
        {
            "refine_queries": "refine_queries",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_edge("refine_queries", "execute_searches")
    builder.add_edge("synthesize_answer", "validate_citations")
    builder.add_edge("validate_citations", END)

    return builder.compile()
