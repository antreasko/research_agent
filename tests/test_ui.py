"""Unit tests for Streamlit UI progress formatting helpers."""

from __future__ import annotations

import app


def test_format_progress_line_covers_key_workflow_events() -> None:
    plan_line = app.format_progress_line(
        "plan_ready",
        {"objective": "Review NSCLC trials", "queries": ["q1", "q2"]},
    )
    assert plan_line is not None
    assert "2 queries" in plan_line
    assert "Review NSCLC trials" in plan_line

    val_line = app.format_progress_line(
        "validation_complete",
        {"citations_count": 3, "validity_rate": 1.0},
    )
    assert val_line is not None
    assert "3" in val_line
    assert "100%" in val_line

    stop_line = app.format_progress_line(
        "assessment_complete",
        {
            "skipped_llm_due_to_budget": True,
            "stop_reason": "Completed 2/2 search rounds — writing answer.",
        },
    )
    assert stop_line == "Completed 2/2 search rounds — writing answer."

    assert app.format_progress_line("unknown_event", {}) is None
