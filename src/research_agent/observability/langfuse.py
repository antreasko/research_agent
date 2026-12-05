"""Optional Langfuse v5 OpenTelemetry tracing for LangGraph, Claude, and Tavily."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import structlog

from research_agent.config import ExecutionBudget, Settings

logger = structlog.get_logger(__name__)


def _mask_sensitive_payload(*, data: Any) -> Any:
    """Redact trace payloads when LANGFUSE_MASK_CONTENT=true."""
    if isinstance(data, str):
        return f"[redacted:{len(data)} chars]"
    if isinstance(data, dict):
        return {k: _mask_sensitive_payload(data=v) for k, v in data.items()}
    if isinstance(data, list):
        return [_mask_sensitive_payload(data=item) for item in data]
    return data


def _update_observation(
    observation: Any,
    *,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
    usage_details: dict[str, int] | None = None,
    error: str | None = None,
) -> None:
    """Safely update an active Langfuse observation without failing caller logic."""
    if observation is None:
        return
    kwargs: dict[str, Any] = {}
    if output is not None:
        kwargs["output"] = output
    if metadata:
        kwargs["metadata"] = metadata
    if usage_details:
        kwargs["usage_details"] = usage_details
    if error:
        kwargs["level"] = "ERROR"
        kwargs["status_message"] = error
    try:
        observation.update(**kwargs)
    except Exception as exc:
        logger.debug("langfuse_observation_update_failed", error=str(exc))


@dataclass
class ToolSpanHandle:
    """Handle for recording outputs, credits, usage, and errors on a Langfuse span."""

    _observation: Any = None

    def finish(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        usage_details: dict[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        """Record final output, metadata, usage, and optional error on the observation."""
        _update_observation(
            self._observation,
            output=output,
            metadata=metadata,
            usage_details=usage_details,
            error=error,
        )


@dataclass
class TraceHandle(ToolSpanHandle):
    """Handle returned for a top-level research run trace."""

    trace_id: str | None = None
    trace_url: str | None = None
    callbacks: list[Any] = field(default_factory=list)


class ObservabilityManager:
    """Optional Langfuse v5 tracer; degrades cleanly to a no-op when unconfigured."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        callback_factory: Any | None = None,
        propagate_fn: Any | None = None,
    ) -> None:
        """Initialize Langfuse tracing from settings or injected test doubles."""
        self._settings = settings
        self._public_key = (settings.langfuse_public_key or "").strip() or None
        secret_raw = settings.langfuse_secret_key
        self._secret_key = (secret_raw.get_secret_value().strip() if secret_raw else "") or None
        self._client = client
        self._callback_factory = callback_factory
        self._propagate_fn = propagate_fn
        self._enabled = client is not None or bool(self._public_key and self._secret_key)

        if self._enabled and self._client is None:
            self._init_langfuse_sdk()

    @property
    def enabled(self) -> bool:
        """Return True when Langfuse tracing is active."""
        return self._enabled and self._client is not None

    def _init_langfuse_sdk(self) -> None:
        """Lazily initialize the Langfuse SDK client and LangChain callback factory."""
        # Lazy import keeps the optional `observability` extra decoupled from core runtime.
        try:
            from langfuse import Langfuse, propagate_attributes
            from langfuse.langchain import CallbackHandler
        except ImportError:
            logger.warning(
                "langfuse_not_installed",
                hint="Install optional extra: uv sync --extra observability",
            )
            self._enabled = False
            return

        init_kwargs: dict[str, Any] = {
            "public_key": self._public_key,
            "secret_key": self._secret_key,
            "base_url": self._settings.langfuse_base_url,
        }
        if self._settings.langfuse_mask_content:
            init_kwargs["mask"] = _mask_sensitive_payload

        try:
            self._client = Langfuse(**init_kwargs)
            self._callback_factory = lambda: CallbackHandler(public_key=self._public_key)
            self._propagate_fn = propagate_attributes
        except Exception as exc:
            logger.warning("langfuse_init_failed", error=str(exc))
            self._enabled = False
            self._client = None

    def _resolve_trace_identity(self) -> tuple[str | None, str | None]:
        trace_id = self._client.get_current_trace_id()
        if not trace_id:
            return None, None
        try:
            return trace_id, self._client.get_trace_url(trace_id=trace_id)
        except Exception as exc:
            logger.debug("langfuse_trace_url_unavailable", error=str(exc))
            return trace_id, None

    def _trace_metadata(
        self,
        *,
        request_id: str,
        profile_name: str,
        budget: ExecutionBudget,
    ) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "profile": profile_name,
            "max_iterations": budget.max_iterations,
            "max_results_per_query": budget.max_results_per_query,
            "max_tavily_credits": budget.max_tavily_credits,
            "planner_model": self._settings.anthropic_planner_model,
            "synthesis_model": self._settings.anthropic_synthesis_model,
        }

    @contextmanager
    def start_research_trace(
        self,
        *,
        question: str,
        request_id: str,
        profile_name: str,
        budget: ExecutionBudget,
        trace_name: str = "scientific-research-run",
        extra_tags: list[str] | None = None,
    ) -> Iterator[TraceHandle]:
        """Open a root Langfuse agent span and attach LangGraph callbacks for a run."""
        if not self.enabled or self._client is None:
            yield TraceHandle()
            return

        metadata = self._trace_metadata(
            request_id=request_id, profile_name=profile_name, budget=budget
        )
        tags = ["scientific-research", profile_name, *(extra_tags or [])]
        propagate_cm = (
            self._propagate_fn(
                session_id=request_id,
                trace_name=trace_name,
                tags=tags,
                metadata={"profile": profile_name},
            )
            if self._propagate_fn is not None
            else nullcontext()
        )
        with (
            self._client.start_as_current_observation(
                name=trace_name,
                as_type="agent",
                input={"question": question},
                metadata=metadata,
            ) as root_obs,
            propagate_cm,
        ):
            try:
                trace_id, trace_url = self._resolve_trace_identity()
                callbacks = [self._callback_factory()] if self._callback_factory else []
                yield TraceHandle(
                    trace_id=trace_id,
                    trace_url=trace_url,
                    callbacks=callbacks,
                    _observation=root_obs,
                )
            finally:
                self.flush()

    @contextmanager
    def trace_tool(
        self,
        *,
        name: str,
        input_data: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ToolSpanHandle]:
        """Open a nested Langfuse tool span for external calls like Tavily Search/Extract."""
        if not self.enabled or self._client is None:
            yield ToolSpanHandle()
            return
        with self._client.start_as_current_observation(
            name=name,
            as_type="tool",
            input=input_data,
            metadata=metadata or {},
        ) as obs:
            yield ToolSpanHandle(_observation=obs)

    def record_score(
        self,
        *,
        trace_id: str | None,
        name: str,
        value: float,
        comment: str | None = None,
        data_type: str = "NUMERIC",
    ) -> None:
        """Attach an evaluation metric score to an existing Langfuse trace."""
        if not self.enabled or self._client is None or not trace_id:
            return
        try:
            self._client.create_score(
                trace_id=trace_id,
                name=name,
                value=value,
                data_type=data_type,
                comment=comment,
            )
        except Exception as exc:
            logger.debug("langfuse_score_failed", score_name=name, error=str(exc))

    def flush(self) -> None:
        """Flush buffered Langfuse traces and scores."""
        if not self.enabled or self._client is None:
            return
        try:
            self._client.flush()
        except Exception as exc:
            logger.debug("langfuse_flush_failed", error=str(exc))
