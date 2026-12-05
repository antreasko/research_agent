.PHONY: help install run run-evidence run-json ui docker-build docker-ui eval eval-quick eval-variance test lint format check

DEFAULT_QUESTION := What are the latest Phase II and Phase III clinical trials for non-small cell lung cancer?
Q ?= $(DEFAULT_QUESTION)
PROFILE ?= pharma
EVAL_ARGS ?=
IMAGE_NAME ?= scientific-research-agent

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Sync runtime, observability, eval, and dev dependencies with uv (UI is opt-in via make ui)
	uv sync --extra observability --extra eval --dev

run: ## Run the research agent (override with Q="..." PROFILE=pharma|general)
	uv run research-agent "$(Q)" --profile "$(PROFILE)"

run-evidence: ## Run the research agent and display the full ranked evidence table
	uv run research-agent "$(Q)" --profile "$(PROFILE)" --show-evidence

run-json: ## Run and emit structured JSON output
	uv run research-agent "$(Q)" --profile "$(PROFILE)" --json

ui: ## Launch the minimal Streamlit UI
	uv run --extra ui --extra observability streamlit run app.py

docker-build: ## Build the Docker image containing the agent and Streamlit UI
	docker build -t $(IMAGE_NAME) .

docker-ui: ## Run the Streamlit UI container on http://localhost:8501 (loads .env)
	docker run --rm -p 8501:8501 --env-file .env $(IMAGE_NAME)

eval: ## Run DeepEval + deterministic benchmark comparing adaptive agent vs baseline (override with EVAL_ARGS="--limit 2")
	uv run --extra eval --extra observability python -m evals.run_eval $(EVAL_ARGS)

eval-quick: ## Run a quick 2-case evaluation smoke test (q01_flaura & q02_codebreak200)
	uv run --extra eval --extra observability python -m evals.run_eval --limit 2

eval-variance: ## Run each case 3x (no judge, no baseline) and report run-to-run variability (override with EVAL_ARGS)
	uv run --extra eval --extra observability python -m evals.run_eval --repeats 3 --skip-deepeval --skip-baseline $(EVAL_ARGS)

test: ## Run the offline unit and integration test suite
	uv run pytest -v

lint: ## Run Ruff static checks
	uv run ruff check src tests evals app.py

format: ## Format code and auto-fix lint issues with Ruff
	uv run ruff format src tests evals app.py
	uv run ruff check --fix src tests evals app.py

check: lint test ## Run both linting and tests
