"""Anthropic Claude client implementing LLMProvider via ChatAnthropic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Literal, Protocol, TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from research_agent.config import Settings
from research_agent.models import TokenUsage
from research_agent.providers._common import (
    extract_token_usage,
    invoke_structured_with_fallback,
)

ModelTier = Literal["planner", "synthesis"]
TModel = TypeVar("TModel", bound=BaseModel)

__all__ = [
    "AnthropicProvider",
    "LLMProvider",
    "LLMResult",
    "ModelTier",
    "extract_token_usage",
]


@dataclass
class LLMResult(Generic[TModel]):
    """Structured LLM output paired with exact token usage and model ID."""

    parsed: TModel
    usage: TokenUsage
    model_id: str


class LLMProvider(Protocol):
    """Protocol implemented by AnthropicProvider and test mocks."""

    async def invoke_structured(
        self,
        schema: type[TModel],
        *,
        system_prefix: str,
        user_content: str,
        tier: ModelTier = "planner",
        config: RunnableConfig | None = None,
    ) -> LLMResult[TModel]:
        """Invoke an LLM and return a validated Pydantic model paired with token usage."""
        ...


class AnthropicProvider:
    """Anthropic Claude client implementing LLMProvider with ephemeral prompt caching."""

    def __init__(
        self,
        settings: Settings,
        *,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        """Configure Anthropic credentials, model tiers, and retry limit."""
        self._settings = settings
        self._api_key = api_key or (
            settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        )
        self._max_retries = max_retries
        self._models: dict[ModelTier, ChatAnthropic] = {}

    def model_id_for(self, tier: ModelTier) -> str:
        """Return the configured Claude model ID for `tier`."""
        return (
            self._settings.anthropic_planner_model
            if tier == "planner"
            else self._settings.anthropic_synthesis_model
        )

    def get_chat_model(self, tier: ModelTier = "planner") -> ChatAnthropic:
        """Return a cached ChatAnthropic client configured for the requested tier."""
        if tier not in self._models:
            # Omit temperature: Claude 5.x models (e.g. Opus 5.5) reject non-default sampling params.
            kwargs: dict[str, Any] = {
                "model": self.model_id_for(tier),
                "max_tokens": 4096 if tier == "planner" else 8192,
                "reasoning_effort": "low" if tier == "planner" else "medium",
                "timeout": self._settings.anthropic_timeout_seconds,
                "max_retries": 0,  # Explicit retry loop handles backoff + Retry-After
            }
            if self._api_key:
                kwargs["api_key"] = self._api_key
            self._models[tier] = ChatAnthropic(**kwargs)
        return self._models[tier]

    async def invoke_structured(
        self,
        schema: type[TModel],
        *,
        system_prefix: str,
        user_content: str,
        tier: ModelTier = "planner",
        config: RunnableConfig | None = None,
    ) -> LLMResult[TModel]:
        """Invoke Claude with ephemeral prompt caching and structured output fallback."""
        model_id = self.model_id_for(tier)
        messages: list[Any] = [
            SystemMessage(
                content=[
                    {
                        "type": "text",
                        "text": system_prefix,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            ),
            HumanMessage(content=user_content),
        ]
        parsed, usage = await invoke_structured_with_fallback(
            self.get_chat_model(tier),
            schema,
            messages,
            model_id=model_id,
            config=config,
            max_retries=self._max_retries,
            provider_name="anthropic",
        )
        return LLMResult(parsed=parsed, usage=usage, model_id=model_id)
