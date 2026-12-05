"""Shared retry, Retry-After, and structured-output helpers for provider clients."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any, Literal, TypeVar

import structlog
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from research_agent.models import TokenUsage

logger = structlog.get_logger(__name__)

T = TypeVar("T")
TModel = TypeVar("TModel", bound=BaseModel)

RETRYABLE_ERROR_TOKENS = (
    "ratelimit",
    "rate limit",
    "too many requests",
    "timeout",
    "apiconnection",
    "connection",
    "internalserver",
    "overloaded",
    "temporarily",
    "502",
    "503",
    "504",
)


def extract_retry_after(exc: BaseException) -> float | None:
    """Parse a Retry-After header (seconds) from an HTTP/SDK exception if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def is_retryable_error(exc: BaseException, *, extra_statuses: tuple[int, ...] = ()) -> bool:
    """Return True for transient rate-limit, timeout, connection, or 5xx errors."""
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if isinstance(status, int) and (
        status == 429 or status in extra_statuses or 500 <= status < 600
    ):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(token in name or token in msg for token in RETRYABLE_ERROR_TOKENS)


async def call_with_retries(
    coro_factory: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    log_event: str,
    extra_statuses: tuple[int, ...] = (),
    base_delay: float = 0.75,
    max_delay: float = 10.0,
) -> T:
    """Invoke an async callable with exponential jitter backoff and Retry-After support."""
    last_exc: BaseException | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            last_exc = exc
            if not is_retryable_error(exc, extra_statuses=extra_statuses) or attempt >= max_retries:
                raise
            retry_after = extract_retry_after(exc)
            delay = (
                retry_after
                if retry_after is not None
                else (base_delay * (2 ** (attempt - 1))) + random.uniform(0.0, 0.35)
            )
            logger.warning(
                log_event,
                attempt=attempt,
                delay_seconds=round(delay, 2),
                error=type(exc).__name__,
            )
            await asyncio.sleep(min(delay, max_delay))
    raise last_exc  # pragma: no cover


def extract_token_usage(raw_message: Any) -> TokenUsage:
    """Extract base and prompt-cache token counts from a LangChain AIMessage."""
    usage_meta = getattr(raw_message, "usage_metadata", None) or {}
    if not isinstance(usage_meta, dict):
        return TokenUsage()
    input_tokens = int(usage_meta.get("input_tokens") or 0)
    output_tokens = int(usage_meta.get("output_tokens") or 0)
    details = usage_meta.get("input_token_details") or {}
    cache_read = int(details.get("cache_read") or 0)
    cache_creation = int(details.get("cache_creation") or 0)
    # LangChain usage_metadata may include cached tokens inside input_tokens; keep base non-negative.
    cached_total = cache_read + cache_creation
    base_input = (
        max(0, input_tokens - cached_total)
        if (cached_total > 0 and input_tokens >= cached_total)
        else input_tokens
    )
    return TokenUsage(
        input_tokens=base_input,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_creation,
        cache_read_input_tokens=cache_read,
    )


def validate_structured_result(
    schema: type[TModel],
    result: Any,
    *,
    method: str,
) -> tuple[TModel, TokenUsage]:
    """Validate a `with_structured_output(include_raw=True)` payload and extract usage."""
    parsed = result.get("parsed") if isinstance(result, dict) else result
    raw_msg = result.get("raw") if isinstance(result, dict) else None
    parsing_error = result.get("parsing_error") if isinstance(result, dict) else None
    if parsing_error is not None or parsed is None:
        raise ValueError(f"Structured output parsing failed ({method}): {parsing_error}")
    if not isinstance(parsed, schema):
        parsed = schema.model_validate(parsed)
    return parsed, extract_token_usage(raw_msg)


async def invoke_structured_with_fallback(
    chat_model: Any,
    schema: type[TModel],
    messages: list[Any],
    *,
    model_id: str,
    config: RunnableConfig | None,
    max_retries: int,
    provider_name: str,
) -> tuple[TModel, TokenUsage]:
    """Invoke a chat model with `json_schema` structured output, falling back to `function_calling`."""
    methods: tuple[Literal["json_schema", "function_calling"], ...] = (
        "json_schema",
        "function_calling",
    )
    last_error: Exception | None = None
    for method in methods:
        try:
            structured = chat_model.with_structured_output(
                schema,
                include_raw=True,
                method=method,
            )
            result = await call_with_retries(
                lambda s=structured: s.ainvoke(messages, config=config),
                max_retries=max_retries,
                log_event=f"{provider_name}_retry",
            )
            return validate_structured_result(schema, result, method=method)
        except Exception as exc:
            last_error = exc
            if is_retryable_error(exc):
                raise
            logger.warning(
                f"{provider_name}_structured_output_fallback",
                model=model_id,
                schema=schema.__name__,
                method=method,
                error=str(exc),
            )
    raise RuntimeError(
        f"Failed to produce valid structured output for {schema.__name__}: {last_error}"
    ) from last_error
