# Scientific Research Agent

A research agent that finds clinical trial evidence on the web with **Tavily** and answers with **Claude**. Every claim is linked to a retrieved source and checked in code. It's built with **LangGraph**, with optional **Langfuse** tracing and a **DeepEval** benchmark.

## Documentation

The `docs/` folder holds:

| Document | What it's for |
|---|---|
| [`docs/project_description.md`](docs/project_description.md) | **Start here.** The concept, how the agent works, how Tavily is used, how results are kept accurate, the evals, known limits, and how to improve and scale it. A 10-15 minute read. |
| [`docs/building_research_agent.md`](docs/building_research_agent.md) | The record of how this was built: my main coding-agent chat thread, exported from Cursor. |
| [`docs/UI_snippet.pdf`](docs/UI_snippet.pdf) | Screenshots of the UI answering a real question. |

[`AGENTS.md`](AGENTS.md) in the root holds the coding standards that I and the coding agents followed.

## Repository layout

```text
src/research_agent/
  cli.py                 # Command-line interface (research-agent)
  runner.py              # Shared entry point used by the CLI, the UI and the evals
  config.py              # Settings from .env, per-run limits, domain profiles
  models.py              # Data structures (plans, sources, answers, metrics)
  graph/                 # LangGraph steps, routing, prompts and graph wiring
  providers/             # Anthropic (Claude) and Tavily clients, shared retry logic
  retrieval/             # Source ranking, duplicate detection, variety, broken-page checks
  validation/            # Citation checks and quote/number checks
  observability/         # Langfuse tracing
configs/profiles/        # Domain profiles: pharma (default) and general
app.py                   # Streamlit UI
Dockerfile               # Container image for the agent and Streamlit UI
evals/                   # Benchmark: dataset, baseline, checks, LLM judge, reports
evals/results/           # Saved eval results (JSON)
tests/                   # Offline test suite (Tavily and Claude mocked)
docs/                    # Project description, build record, UI screenshots
```

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for dependencies
- An Anthropic API key and a Tavily API key ([app.tavily.com](https://app.tavily.com))
- Optional: Langfuse keys for tracing ([cloud.langfuse.com](https://cloud.langfuse.com))

## Install

```bash
make install
```

This installs the agent, Langfuse tracing, the eval tools and the dev tools. The UI is installed on demand the first time you run `make ui`.

## Configure the environment

Copy the example file and add your keys:

```bash
cp env.example .env
```

| Variable | Default | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | required | Claude API key |
| `TAVILY_API_KEY` | required | Tavily API key |
| `ANTHROPIC_PLANNER_MODEL` | `claude-opus-5-5` | Model for planning and the "enough evidence?" check |
| `ANTHROPIC_SYNTHESIS_MODEL` | `claude-sonnet-5-5` | Model that writes the answer |
| `ANTHROPIC_EVAL_MODEL` | `claude-opus-5-5` | Judge model used in the evals |
| `ANTHROPIC_TIMEOUT_SECONDS` | `180` | Time limit for one Claude call |
| `DEFAULT_PROFILE` | `pharma` | Domain profile: `pharma` or `general` |
| `DEFAULT_MAX_ITERATIONS` | `2` | Search rounds per question (2 = one extra round for gaps) |
| `DEFAULT_MAX_RESULTS_PER_QUERY` | `5` | Results per Tavily search (1–20) |
| `DEFAULT_MAX_TAVILY_CREDITS` | `8` | Tavily credit limit per question |
| `DEFAULT_TIMEOUT_SECONDS` | `300` | Time limit for one whole run |
| `ENABLE_CACHE` | `true` | Reuse identical Tavily searches for 15 minutes |
| `LOG_LEVEL` | `INFO` | Log detail |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | unset | Turn on Langfuse tracing |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse server |
| `LANGFUSE_MASK_CONTENT` | `false` | Hide questions and answers in traces |

Never commit `.env`; it's already in `.gitignore`. The reasons behind the default limits are in [`docs/project_description.md`](docs/project_description.md#choosing-the-limits).

## Run the agent

```bash
make run
```

This asks the default question (*"What are the latest Phase II and Phase III clinical trials for non-small cell lung cancer?"*) with the `pharma` profile, shows live progress, then prints the answer, findings, references and run metrics.

Ask your own question or switch profile:

```bash
make run Q="What are the resistance mechanisms to KRAS G12C inhibitors?" PROFILE=pharma
```

```bash
make run Q="What are recent advances in solid-state batteries?" PROFILE=general
```

Other output options:

```bash
make run-evidence   # also show the full ranked source table
```

```bash
make run-json       # machine-readable JSON output
```

You can also call the CLI directly to override settings for one run:

```bash
uv run research-agent "Your question" --profile pharma --max-iterations 3 --max-credits 12
```

| Option | What it does |
|---|---|
| `--profile`, `-p` | `pharma` or `general` |
| `--domain-mode` | `prefer` (default) boosts trusted sites, `restrict` uses only trusted sites, `open` searches the whole web |
| `--max-iterations` | Search rounds |
| `--max-credits` | Tavily credit limit |
| `--timeout` | Time limit for the run, in seconds |
| `--planner-model`, `--synthesis-model` | Use different Claude models |
| `--show-evidence` | Show the ranked source table |
| `--json` | JSON output |

If Langfuse keys are set, a trace link is printed at the end of each run.

## Run the UI

```bash
make ui
```

This opens a Streamlit app in your browser. Choose a profile, source policy and limits in the sidebar, ask a question, and watch the progress live. You can expand each reference to see the passage that was used.

Or run the UI in Docker (loads `.env` at runtime and serves on `http://localhost:8501`):

```bash
make docker-build
make docker-ui
```

## Run the evals

The evals compare the agent with a simple baseline (one Tavily search + one Claude answer) on 10 lung cancer questions in `evals/dataset.yaml`. They use live API credits.

```bash
make eval-quick                                   # first 2 questions, a quick check
```

```bash
make eval                                         # all 10 questions
```

```bash
make eval EVAL_ARGS="--repeats 3"                 # all 10 questions, 3 runs each
```

```bash
make eval EVAL_ARGS="--case q04_tigit_conflicting"   # one question
```

```bash
make eval EVAL_ARGS="--skip-deepeval"             # code checks only, no judge cost
```

```bash
make eval-variance                                # 3 runs each, code checks only, no baseline
```

| Option (via `EVAL_ARGS`) | What it does |
|---|---|
| `--limit N` | Run only the first N questions |
| `--case ID` | Run one question by its ID |
| `--repeats N` | Run each question N times, with the search cache off |
| `--skip-deepeval` | Skip the LLM judge; run code checks only |
| `--skip-baseline` | Run the agent only |
| `--concurrency N` | Questions run at the same time (1–6) |
| `--dataset PATH`, `--output-dir PATH` | Use another dataset or results folder |

Results are saved as JSON in `evals/results/`. With Langfuse keys set, every eval run is traced and its scores are attached to the trace. The latest results and what they mean are in [`docs/project_description.md`](docs/project_description.md#deepeval-framework).

## Tests and code quality

```bash
make test     # offline test suite, no API keys or credits needed
```

```bash
make lint     # Ruff checks
```

```bash
make format   # Ruff formatting and auto-fixes
```

```bash
make check    # lint + tests
```

## All make commands

| Command | What it does |
|---|---|
| `make help` | List all commands |
| `make install` | Install dependencies |
| `make run` | Run the agent (`Q="..."`, `PROFILE=pharma\|general`) |
| `make run-evidence` | Run and show the ranked source table |
| `make run-json` | Run with JSON output |
| `make ui` | Start the Streamlit UI |
| `make docker-build` | Build the Docker image (agent + Streamlit UI) |
| `make docker-ui` | Run the Streamlit UI container on `http://localhost:8501` using `.env` |
| `make eval` | Full benchmark vs baseline (`EVAL_ARGS="..."`) |
| `make eval-quick` | Benchmark on the first 2 questions |
| `make eval-variance` | 3 runs per question, code checks only |
| `make test` | Offline tests |
| `make lint` | Ruff checks |
| `make format` | Ruff formatting |
| `make check` | Lint and tests |
