"""Application settings, domain profiles, and execution budgets."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_DIR = PROJECT_ROOT / "configs" / "profiles"


class ExecutionBudget(BaseModel):
    """Hard runtime and Tavily credit bounds for a single research run."""

    max_iterations: int = Field(default=2, ge=1, le=5)
    max_queries_per_iter: int = Field(default=2, ge=1, le=6)
    max_results_per_query: int = Field(default=5, ge=1, le=20)
    max_extract_urls: int = Field(default=1, ge=0, le=10)
    max_tavily_credits: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=300.0, ge=5.0, le=600.0)
    max_evidence_items: int = Field(default=8, ge=1, le=20)
    max_context_chars: int = Field(default=14_000, ge=2_000, le=80_000)
    min_relevance_score: float = Field(default=0.35, ge=0.0, le=1.0)


class DomainProfile(BaseModel):
    """Declarative domain configuration controlling source policy and rubric."""

    name: str
    display_name: str
    description: str = ""
    default_domain_mode: Literal["prefer", "restrict"] = "prefer"
    trusted_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    domain_authority_weights: dict[str, float] = Field(default_factory=dict)
    primary_extract_domains: list[str] = Field(default_factory=list)
    role_instructions: str
    terminology_hints: list[str] = Field(default_factory=list)
    evidence_grading_rubric: str = ""

    def authority_weight_for(self, domain: str) -> float:
        """Return authority weight in [0.0, 1.0] for a normalized host/domain."""
        host = domain.lower().removeprefix("www.")
        if host in self.domain_authority_weights:
            return self.domain_authority_weights[host]
        # Suffix match for subdomains (e.g., www.fda.gov or sub.nature.com)
        for configured, weight in self.domain_authority_weights.items():
            norm = configured.lower().removeprefix("www.")
            if host == norm or host.endswith(f".{norm}"):
                return weight
        for trusted in self.trusted_domains:
            norm = trusted.lower().removeprefix("www.")
            if host == norm or host.endswith(f".{norm}"):
                return 0.75
        return 0.35

    def is_trusted_domain(self, domain: str) -> bool:
        """Check whether a normalized host belongs to the configured trusted list."""
        host = domain.lower().removeprefix("www.")
        for trusted in self.trusted_domains:
            norm = trusted.lower().removeprefix("www.")
            if host == norm or host.endswith(f".{norm}"):
                return True
        return False

    def is_primary_extract_domain(self, domain: str) -> bool:
        """Check whether a domain warrants deeper Tavily Extract when snippets are thin."""
        host = domain.lower().removeprefix("www.")
        for target in self.primary_extract_domains:
            norm = target.lower().removeprefix("www.")
            if host == norm or host.endswith(f".{norm}"):
                return True
        return False


class Settings(BaseSettings):
    """Environment-backed runtime settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    tavily_api_key: SecretStr | None = Field(default=None, alias="TAVILY_API_KEY")

    # Anthropic Claude models (verified Dec 2026 Claude API IDs; overridable via env)
    anthropic_planner_model: str = Field(
        default="claude-opus-5-5",
        alias="ANTHROPIC_PLANNER_MODEL",
    )
    anthropic_synthesis_model: str = Field(
        default="claude-sonnet-5-5",
        alias="ANTHROPIC_SYNTHESIS_MODEL",
    )
    anthropic_eval_model: str = Field(
        default="claude-opus-5-5",
        alias="ANTHROPIC_EVAL_MODEL",
    )

    # Request timeouts & concurrency
    anthropic_timeout_seconds: float = Field(default=180.0, alias="ANTHROPIC_TIMEOUT_SECONDS")
    tavily_timeout_seconds: float = Field(default=15.0, alias="TAVILY_TIMEOUT_SECONDS")
    tavily_max_concurrency: int = Field(default=4, alias="TAVILY_MAX_CONCURRENCY")

    # Execution defaults (adaptive 2-round budget; override via env or CLI flags)
    default_profile: str = Field(default="pharma", alias="DEFAULT_PROFILE")
    default_max_iterations: int = Field(default=2, alias="DEFAULT_MAX_ITERATIONS")
    default_max_results_per_query: int = Field(
        default=5, ge=1, le=20, alias="DEFAULT_MAX_RESULTS_PER_QUERY"
    )
    default_max_tavily_credits: int = Field(default=8, alias="DEFAULT_MAX_TAVILY_CREDITS")
    default_timeout_seconds: float = Field(default=300.0, alias="DEFAULT_TIMEOUT_SECONDS")
    max_question_chars: int = Field(default=2_000, alias="MAX_QUESTION_CHARS")

    enable_cache: bool = Field(default=True, alias="ENABLE_CACHE")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Optional Langfuse settings
    langfuse_public_key: str | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_BASE_URL")
    langfuse_mask_content: bool = Field(default=False, alias="LANGFUSE_MASK_CONTENT")

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        return value.upper()

    def default_budget(self) -> ExecutionBudget:
        """Build the default ExecutionBudget from environment settings."""
        return ExecutionBudget(
            max_iterations=self.default_max_iterations,
            max_results_per_query=self.default_max_results_per_query,
            max_tavily_credits=self.default_max_tavily_credits,
            timeout_seconds=self.default_timeout_seconds,
        )

    def require_api_keys(self) -> tuple[str, str]:
        """Validate required Anthropic and Tavily keys and return raw values."""
        missing: list[str] = []
        if not self.anthropic_api_key or not self.anthropic_api_key.get_secret_value().strip():
            missing.append("ANTHROPIC_API_KEY")
        if not self.tavily_api_key or not self.tavily_api_key.get_secret_value().strip():
            missing.append("TAVILY_API_KEY")
        if missing:
            raise ValueError(
                f"Missing required environment variable(s): {', '.join(missing)}. "
                "Set them in your shell or in a local .env file (see env.example)."
            )
        return (
            self.anthropic_api_key.get_secret_value().strip(),  # type: ignore[union-attr]
            self.tavily_api_key.get_secret_value().strip(),  # type: ignore[union-attr]
        )


@lru_cache(maxsize=4)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()


def load_profile(name: str, profiles_dir: Path | None = None) -> DomainProfile:
    """Load and validate a YAML domain profile by name."""
    base_dir = profiles_dir or DEFAULT_PROFILES_DIR
    profile_path = base_dir / f"{name}.yaml"
    if not profile_path.exists():
        available = sorted(p.stem for p in base_dir.glob("*.yaml"))
        raise FileNotFoundError(
            f"Domain profile '{name}' not found at {profile_path}. "
            f"Available profiles: {', '.join(available) or 'none'}."
        )
    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML profile format in {profile_path}")
    return DomainProfile.model_validate(raw)
