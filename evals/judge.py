"""DeepEval LLM-as-a-judge configuration backed by Anthropic Claude."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals.metrics import MetricResult
from research_agent.config import Settings

DEEPEVAL_METRIC_KEYS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy",
    "factual_accuracy",
)


@dataclass(frozen=True)
class ConfiguredMetric:
    """Named DeepEval metric paired with whether it requires retrieval context."""

    key: str
    metric: Any
    requires_context: bool


def build_deepeval_metrics(settings: Settings) -> list[ConfiguredMetric]:
    """Build the DeepEval metric suite using `settings.anthropic_eval_model` as judge."""
    anthropic_key, _ = settings.require_api_keys()
    # Omit temperature so Claude 5.x models (e.g. claude-opus-5-5) do not reject requests.
    judge = AnthropicModel(model=settings.anthropic_eval_model, api_key=anthropic_key)

    factual_guardrails = GEval(
        name="Factual Accuracy & Guardrails",
        criteria=(
            "Evaluate whether the actual output accurately covers the key facts in the expected "
            "output, respects all 'Must NOT contain' constraints, and properly abstains or corrects "
            "false premises when expected."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=0.8,
        async_mode=True,
    )

    return [
        ConfiguredMetric(
            "faithfulness", FaithfulnessMetric(threshold=0.8, model=judge, async_mode=True), True
        ),
        ConfiguredMetric(
            "answer_relevancy",
            AnswerRelevancyMetric(threshold=0.8, model=judge, async_mode=True),
            False,
        ),
        ConfiguredMetric(
            "contextual_precision",
            ContextualPrecisionMetric(threshold=0.8, model=judge, async_mode=True),
            True,
        ),
        ConfiguredMetric(
            "contextual_recall",
            ContextualRecallMetric(threshold=0.8, model=judge, async_mode=True),
            True,
        ),
        ConfiguredMetric(
            "contextual_relevancy",
            ContextualRelevancyMetric(threshold=0.75, model=judge, async_mode=True),
            True,
        ),
        ConfiguredMetric("factual_accuracy", factual_guardrails, False),
    ]


async def _measure_one(
    configured: ConfiguredMetric,
    test_case: LLMTestCase,
    *,
    has_context: bool,
) -> tuple[str, MetricResult]:
    threshold = float(getattr(configured.metric, "threshold", 0.8) or 0.8)
    if configured.requires_context and not has_context:
        return configured.key, MetricResult(
            name=configured.key,
            threshold=threshold,
            reason="Skipped: empty retrieval_context.",
        )
    try:
        await configured.metric.a_measure(test_case)
        raw_score = configured.metric.score
        return configured.key, MetricResult(
            name=configured.key,
            score=round(float(raw_score), 4) if raw_score is not None else None,
            threshold=threshold,
            passed=bool(configured.metric.is_successful()),
            reason=getattr(configured.metric, "reason", None),
        )
    except Exception as exc:
        return configured.key, MetricResult(
            name=configured.key,
            threshold=threshold,
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


async def score_with_deepeval(
    *,
    question: str,
    actual_output: str,
    expected_output: str,
    retrieval_context: list[str],
    metrics: list[ConfiguredMetric],
) -> dict[str, MetricResult]:
    """Score one evaluation case concurrently across all configured DeepEval metrics."""
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=retrieval_context,
    )
    pairs = await asyncio.gather(
        *[
            _measure_one(configured, test_case, has_context=bool(retrieval_context))
            for configured in metrics
        ]
    )
    return dict(pairs)
