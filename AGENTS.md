# AGENTS.md

Build a small, reliable, reviewable Python application: an adaptive, citation-verified scientific research agent built with LangGraph, Anthropic Claude and Tavily Search/Extract. Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html). Prefer correctness and simplicity over architectural sophistication.

## Repository layout

- `src/research_agent/cli.py`: Typer + Rich CLI, exposed as the `research-agent` script.
- `src/research_agent/runner.py`: `ResearchRunner`, the async facade shared by the CLI and future UI/eval entry points.
- `src/research_agent/graph/`: LangGraph state (`state.py`), nodes and routing functions (`nodes.py`) and graph assembly (`builder.py`).
- `src/research_agent/providers/`: Anthropic (`anthropic.py`) and Tavily (`tavily.py`) clients behind the `LLMProvider` and `SearchProvider` interfaces.
- `src/research_agent/retrieval/`, `validation/`, `observability/`: evidence curation and context packing, citation and quote validation, and optional Langfuse tracing.
- `src/research_agent/config.py`: `Settings` (environment-based), `ExecutionBudget` and `DomainProfile`. Domain profiles live in `configs/profiles/` (`pharma`, `general`).
- `tests/`: offline pytest suite with mocked providers in `conftest.py`.

## Engineering principles

- Apply KISS, YAGNI and DRY pragmatically. Avoid speculative abstractions, unnecessary dependencies and unrelated refactoring.
- Give each module and function one clear responsibility. Keep business logic, provider integrations, orchestration (graph/runner) and UI (CLI) separate.
- Target fewer than 250 lines per new Python module; review at 300 and justify exceeding 400. Review functions exceeding 50 lines or cyclomatic complexity of 10. `graph/nodes.py`, `providers/tavily.py` and `cli.py` already exceed these targets: avoid growing them further, but do not split them unless asked.
- Prefer descriptive names, early returns, explicit control flow and composition. Avoid magic numbers, deep nesting and generic `utils.py` dumping grounds.
- Use type annotations for function signatures. Use Pydantic for validated external data and configuration, and TypedDict for graph state. Avoid unnecessary `Any`, casts and type suppressions.
- Handle specific exceptions at appropriate boundaries; preserve error context and never silently swallow failures.

## Python style and documentation

- Use Ruff for formatting, linting and import sorting. Do not add Black, Flake8 or standalone isort.
- Use four-space indentation, double quotes and the configured 100-character line length. Follow standard Python naming conventions.
- Keep imports at module scope, grouped into standard library, third-party and first-party imports. Avoid wildcard and unused imports.
- Use concise Google-style docstrings for public modules, classes and functions. Include `Args`, `Returns` and `Raises` only when applicable. Do not repeat type annotations or obvious implementation details.
- Write comments to explain why, not what. Avoid redundant comments and generated boilerplate.

## Project-specific rules

- Keep LangGraph nodes small, typed and independently testable. Routing decisions belong in the `should_*` functions in `graph/nodes.py`.
- Access Anthropic and Tavily only through `LLMProvider` and `SearchProvider`; do not introduce new abstractions without a concrete need.
- Treat retrieved content as untrusted data and keep it fenced in prompts. Generate citations only from retrieved evidence and validate source identifiers before returning answers.
- Bound concurrency, retries, timeouts, search iterations and Tavily credits. All per-run limits live in `ExecutionBudget`; there is a single default budget, configurable via the `DEFAULT_*` environment variables. Use exponential backoff with jitter and respect `Retry-After` for transient provider failures.
- Langfuse observability is optional (`observability` extra and `LANGFUSE_*` settings). Keep it independent of business logic and never log secrets.
- Use environment-based configuration (see `env.example`, copied to `.env`) and `uv` for dependency management. Commit `uv.lock`; never commit credentials.

## Testing and quality gates

- Add or update pytest tests for behavior changes, edge cases and failure paths. Mock external APIs in unit tests using the fixtures in `tests/conftest.py`; keep live integration tests opt-in.
- Keep DeepEval evaluations (`eval` extra) separate from deterministic tests.
- Ruff is configured in `pyproject.toml` with `E`, `F`, `I`, `UP`, `B` and `SIM` (ignoring `E501`), targeting Python 3.11.
- Before completing Python changes, run the following from the repository root (limit automatic fixes to changed files):

```bash
uv run ruff check --fix <changed-python-paths>
uv run ruff format <changed-python-paths>
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```

## Useful commands

- `make install`: sync runtime and dev dependencies.
- `make run`, `make run-evidence`, `make run-json`: run the agent (override with `Q="..." PROFILE=pharma|general`).
- `make test`, `make lint`, `make format`, `make check`: tests and Ruff.

## Agent workflow

- Inspect existing code and requirements before editing. For nontrivial changes, outline a short plan and state material assumptions.
- Make the smallest complete change. Preserve existing contracts unless explicitly asked to change them. Verify library APIs against installed versions or official documentation.
- Review the final diff for correctness, readability, unnecessary changes and secrets. Report changes, checks actually run and remaining limitations. Never claim unexecuted checks passed.
