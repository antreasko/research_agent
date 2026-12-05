# Scientific Research Agent

## The concept

For this assignment, I decided to build an agent that helps researchers find clinical trial evidence. It uses Tavily's web search to pull information from trusted sources such as ClinicalTrials.gov, PubMed and the FDA (including openFDA documents). The user asks a question like *"What are the latest Phase II and Phase III trials for lung cancer?"*. The agent searches the web with Tavily, keeps the best sources and writes a short answer, where every claim links to a source it actually found.

I focused on accurate citations, thorough search and reasoning, and removing duplicate sources, because research like this has to be very accurate. The goal is to cut the hours researchers spend searching for this information by hand.

For the implementation, I used Cursor as my coding harness, and the model I used for coding was Gemini 4 Neon, Google's recent model, which I found very fast and efficient for coding tasks. In parallel, I sometimes ran a second thread with Claude Opus 5.5 for more advanced reasoning, and used it to challenge Neon's decisions.

My main Cursor thread is attached in [`building_research_agent.md`](building_research_agent.md), in this folder. I started by working through the problem with Claude, using the assignment description and my initial ideas and asked it to build a plan based on the below:

- Build a reasoning agent that pulls documents, verifies them, searches again when needed, and summarizes the findings.
- Add domain context and a persona to the LLMs through different prompts.
- Use Tavily's API features for targeted web searches: boost trusted sites, exclude sites that won't be relevant, use the relevance score to rank results, and read a full page only when its snippet is too short.
- Integrate Langfuse to track cost, tokens and overall observability.
- Use the DeepEval framework to measure every change, so I could iterate often and see whether success went up or down.
- Build a custom, deterministic scoring system for documents and sources, so the agent doesn't rely entirely on LLM decisions.
- Build a very simple frontend that can easily be spun up and used.
- Write production-quality code: time and cost limits on every run, retries for failed calls, and an offline test suite.
- Use an `AGENTS.md` file for overall coding standards and guidelines.

For the LLMs, I used Anthropic models because I had direct access to them. I created an account on Nebius Token Factory, but I would have had to add credits, so I preferred the models I already had for free.

The following sections give a brief walkthrough of the key design choices, approaches and integrations in this codebase.

I spent time refining the searches and pulling accurate information from them. I didn't think it made sense to go too deep for this assignment, so I've added a section at the end on how to improve it further, as there is a lot of room for improvement.

I created two profiles, which can be switched from the CLI (`--profile pharma` or `--profile general`):
- **`pharma`** (the default), for clinical and drug research. It trusts FDA, EMA, PubMed, PMC, ClinicalTrials.gov, NEJM, The Lancet and other medical journals, and blocks social media and forums (Reddit, Facebook, X, Medium and others). It also defines how evidence is graded. For example, a claim is only *established* if at least one source is the original paper, a trial registry record or a regulator's document, news alone is never enough.
- **`general`**, for any research topic. It targets sites such as arXiv, Nature, Science and `.gov`/`.edu` domains.

Each profile is a small settings file in `configs/profiles/`, so adding a new field means writing a new file, not new code.

Many of the search and agent settings can be changed in the `.env` file: number of search rounds, results per search, the Tavily credit limit, the time limit, and which Claude models to use. The most common ones can also be changed from the CLI and the UI.

## The graph and the agent flow

The agent follows a fixed set of steps (a LangGraph graph), rather than a simple single step agent. That makes every step visible, testable and limited in cost. Claude makes the judgement calls, plain Python does the counting, ranking and checking. A multi step process here is essential to plan queries based on user questions, pull documents, and evaluate these documents, if the criteria is not met then new searches are required.

```mermaid
flowchart TD
    Q["Question"] --> P["1. Plan"]
    P --> S["2. Search"]
    S --> C["3. Rank sources"]
    C -->|"key source too short"| E["4. Read full page"]
    C --> A
    E --> A["5. Enough evidence?"]
    A -->|"gaps found and budget left"| R["6. Search again"]
    R --> S
    A --> W["7. Write answer"]
    W --> V["8. Check citations"]
    V --> OUT["Answer + references"]
```

| Step | Who does it | What happens |
|---|---|---|
| 1. Plan | Claude Opus | Turns the question into 1–2 focused search queries. |
| 2. Search | Tavily Search | Runs the queries in parallel. |
| 3. Rank sources | Python | Removes duplicates, scores each source and keeps the best 8, labelled S1–S8. |
| 4. Read full page | Tavily Extract | Only when an important source returned too little text. |
| 5. Enough evidence? | Claude Opus | Says "sufficient", or names what's missing and suggests new searches. |
| 6. Search again | Python | Sends the new searches back to step 2. At most once by default. |
| 7. Write answer | Claude Sonnet | Writes the answer using only S1–S8, with a short quote from the source for each claim. |
| 8. Check citations | Python | Checks every citation and quote against the real sources, then turns S1–S8 into numbered links. |

Every run has limits on search rounds (2), Tavily credits (8) and time (5 minutes), so it always finishes and its cost is predictable.

### Choosing the limits

I picked the default limits to balance answer quality against cost and waiting time. They can all be changed in `.env`, and the main ones from the CLI and the UI. The reason is multiple iterations will be required to find balance between cost and accuracy, and we shouldn't be relying on default settings, playing around with these settings is essential to understand retrieval and answer quality.

| Setting | Default | Why |
|---|---|---|
| Search rounds | 2 | The first round finds the main evidence, the second fills the gaps Claude found. More rounds would add cost and time to every question. |
| Searches per round | 2 | Two focused searches cover different angles of the question without overlapping too much. |
| Results per search | 5 | 2 searches × 5 results gives about 10 candidates per round, enough to choose the best 8 from. |
| Sources kept | 8 | Enough to cover a question well, while keeping the prompt small and the answer readable. |
| Search depth | fast (1 credit) | Quick and cheap. Deeper search costs 2 credits and is used only when the planner asks for it. |
| Full-page reads | 1 per round | Reading a full page costs extra credits, so it's kept for the one source where it matters most. |
| Tavily credits | 8 | 2 rounds × 2 fast searches = 4 credits, plus room for full-page reads and an occasional deeper search. The agent actually used about 4 per answer in the evals. |
| Time limit | 5 minutes | A typical run takes about 30 seconds - the limit only stops a run that gets stuck. |
| Relevance cutoff | 0.35 | Pages below this Tavily score are dropped, so a trusted site can't rescue an off-topic page. |

### Which models are used where, and why

| Step | Model | Why |
|---|---|---|
| Plan, and "enough evidence?" | Claude Opus 5.5 | These steps decide what to search for, so they get the strongest model. Their output is short, so the cost stays low. |
| Write the answer | Claude Sonnet 5.5 | The answer is long, and Sonnet is faster and cheaper for long text. |
| Judge in the evals | Claude Opus 5.5 | The strongest model scores the answers. |

Every model reply must follow a fixed structure (checked with Pydantic), so the code never has to guess what the model meant.

## How Tavily is used

Tavily does two jobs in this agent: **Search** finds pages on the web, and **Extract** reads the full text of a single page. All Tavily code is in `providers/tavily.py`.

**Searching**

- **Trusted sites first, but not only them.** Each profile has a list of trusted sites, such as PubMed, ClinicalTrials.gov and the FDA. I ask Tavily to *prefer* these sites rather than search *only* them. Restricting the search can return nothing for a new or niche topic, while preferring them still puts good sources on top. Sites that are never useful for research, such as social media and forums, are blocked completely.
- **Passages, not one-line snippets.** For each page, Tavily returns the three passages most relevant to the query, so the model gets enough real text to quote from, usually without reading the whole page.
- **The planner sets the search options.** Most searches use Tavily's fast mode, which is cheap and quick. The planner asks for a deeper search only when a question needs it, and adds a date filter only for "latest" or "recent" questions.
- **No ready-made answers.** Tavily can write its own summary answer, but I turned that off. Every claim must come from a page we can quote and check.

**Ranking what comes back**

Tavily gives every result a relevance score. I use it in two ways: as the biggest part of each source's ranking score, and as a cutoff, so a page that isn't really about the question is dropped, even if it comes from a trusted site.

**Reading a full page (Extract)**

Extract costs extra, so it runs only when it's worth it: when one of the top sources returned too little text, or came back as a captcha or "access denied" page. The question is sent along, so Extract returns only the parts of the page that matter.

**Keeping cost and failures under control**

Every run has a Tavily credit limit, and the credits each call uses are counted as it runs. Searches run in parallel, but only a few at a time, and each has a timeout. If Tavily is busy or a call fails, the agent waits a little longer each time before retrying, and follows Tavily's own "retry after" instruction when it sends one. Identical searches repeated within 15 minutes are served from a cache, so they aren't paid for twice.

**In practice:** across 30 eval runs, the agent used about 4 Tavily credits per answer, and most of its cited sources came from trusted sites.

## Making results accurate

This is where I spent most of my time. In the first runs, the answers looked good, but when I read them closely I found several problems:

- **The same paper appeared two or three times,** because it was on PubMed, PMC and the publisher's site. That wasted source slots and made one paper look like several.
- **One news story filled half the sources.** Four articles about the same FDA decision pushed out other trials.
- **Some pages were broken:** captcha pages, cut-off text, or a page whose title belonged to one paper and whose text to another. A claim based on one of these was still marked as verified.
- **The grades were too generous.** A trial reported only in the news was graded *established*.
- **Follow-up searches were stuffed with keywords,** mixing three drugs and several topics in one search, which brings back weak results.
- **The quote check accepted changed numbers.** A quote saying "75%" passed when the source said "57%", because the words were almost the same.

Here's how the agent handles each of these now.

**Picking the best sources**
1. **Same page counted once.** Web addresses are cleaned (tracking codes and `www.` removed) before comparing.
2. **Same paper counted once.** Copies of the same paper on different sites are merged using the paper's ID or a near-identical title, and the best version is kept.
3. **Scoring.** Each source gets a score from three questions: *Is it on topic?* (55%, from Tavily's relevance score), *Is it a trusted site?* (25%, from the profile) and *Is it recent?* (20%).
4. **Dropping off-topic pages.** A page with a low relevance score is dropped, even if it comes from a trusted site.
5. **Variety.** If several articles cover the same story, the later ones are pushed down, so one story can't fill all 8 slots.
6. **Spotting broken pages.** Captcha and "access denied" pages are flagged in code, and the model also flags pages that are cut off or mixed up.

**Searching again**
After the first round, Claude checks the evidence against the question. If something is missing, for example "no Phase III results" or "no recent FDA decision", it suggests 1–2 short, focused searches. The agent runs them, merges the new results with the old ones and ranks everything again. This happens only once by default, and only while credits and time remain.

**Checking the answer**
1. **Only real sources can be cited.** The model may cite only S1–S8. Any other ID or web address is removed.
2. **Quotes are checked.** Each claim comes with a short quote from its source, and code checks that the quote really appears in that source's text. Small wording differences are allowed (punctuation, spacing, a slightly shortened phrase).
3. **Numbers must match exactly.** In research, the numbers *are* the claim, so "close enough" isn't good enough. Every number in the quote must appear in the source, and every number in the claim must appear in its quote or source. Harmless formatting differences still match (`5·8` = `5.8`, `1,234` = `1234`), and digits that are part of a name, like HER2 or KRYSTAL-12, are ignored.
4. **A clear label on every claim:**
   - **VERIFIED**: the quote was found in the source and its numbers match.
   - **CAUTION**: the only sources behind the claim look unreliable.
   - **UNSUPPORTED**: the quote wasn't found, or a number didn't match. The claim stays visible with a warning, so nothing is hidden.
5. **Honest grades.** A claim marked *established* is lowered to *emerging* if none of its sources is a trusted site.
6. **Saying "not enough evidence"** when that's the case, including for made-up drugs or questions built on a false premise.
7. **Web text is treated as untrusted.** It's fenced off in the prompt, so instructions hidden in a web page are ignored.

## DeepEval framework

To measure whether all of this actually helps, I compare the agent against a **baseline**:
- **The baseline** is the simplest possible version: one basic Tavily search and one Claude answer, using the same model the agent uses to write its answers. Any difference therefore comes from the pipeline, not the model.
- **The agent** is the full graph described above.

**The tests:** 10 lung cancer questions covering plain facts, negative trial results, conflicting trials, recent events, a made-up drug and a question with a false premise. Each question lists the facts that must appear and the claims that must not.

**Two kinds of checks:**
- **Checked by code:** valid citations, quotes found in their sources, no duplicate sources, no leaked internal labels, no raw links, and saying "not enough evidence" when expected.
- **Checked by an LLM as a judge:** DeepEval, with Claude Opus 5.5 as the judge, scores factual accuracy, faithfulness to the sources, relevance and how many of the expected facts were covered.

Each question runs 3 times, to see how much the answers change from run to run.

**Results (10 questions × 3 runs):**

| | Agent | Baseline |
|---|---|---|
| Factual accuracy | **0.90** | 0.81 |
| Coverage of expected facts | **0.80** | 0.65 |
| Claims with a verified quote | **97%** | not checked |
| Time per answer | 28.7 s | 6.7 s |
| Tavily credits per answer | 3.9 | 1.0 |

The agent is more accurate and its claims can be checked, but it costs about 4 times more and takes about 4 times longer. The judge is also Claude, so I treat its scores as a guide rather than proof.

**Before vs. after source ranking and quote checks (same 5 questions):**

| | Before (1 round) | After (2 rounds + curation) |
|---|---|---|
| Factual accuracy | 0.92 | **0.94** |
| Faithfulness | 0.99 | **1.00** |
| Trusted sources | 64% | **75%** |
| Quote-verified claims | not checked | **95%** (0 unsupported) |
| Duplicate works / leaked S# IDs | not checked | **0 / 0** |
| Time / Tavily credits | 20.4 s / 2.0 | 25.4 s / 3.5 |

### How I refined the evals

The evals changed as I learned what to look for:

1. **Same model in both systems.** The baseline uses the same Claude model as the agent's answer step, so the comparison measures the pipeline, not the model.
2. **Tricky questions added on purpose.** A made-up drug and a question with a false premise check that the agent says "not enough evidence" instead of making something up.
3. **A code check for every problem I found.** Each time a problem showed up in a real run (duplicate papers, leaked S1–S8 labels, quotes not found in sources), I added a check for it, so it can't come back unnoticed.
4. **Repeated runs instead of one.** A single run was misleading: each run of the same question found different trials. Each question now runs 3 times with the search cache turned off, and the report shows how much the answers and cited sources change.
5. **Before and after on the same questions.** I compared the same 5 questions before and after the source-ranking and quote-checking changes, to see whether they actually helped.
6. **Cheap quick checks.** `make eval-quick` runs 2 questions, and `--skip-deepeval` runs only the code checks with no judge cost, so I could test small changes quickly.
7. **Scores linked to traces.** Every eval run is traced in Langfuse with its scores attached, so a low score leads straight to the step that caused it.

Next for the evals: a bigger test set, a judge from a different model family, rerunning after the stricter number check, and comparing runs with different limits (for example 1 vs 2 search rounds) to show what each part adds.

## Code quality and tests

- An offline test suite (60 tests) runs with Tavily and Claude mocked, so it's fast and free. It covers the graph, source ranking, duplicate detection, citation and quote checks (including changed numbers), retries and the CLI.
- The code follows the Google Python style guide, with Ruff for formatting and linting. `AGENTS.md` sets the coding rules for both me and the coding agents.
- API keys are read only from `.env`, which is never committed.

## Langfuse

I used Langfuse because when an answer is wrong, I want to see *which step* caused it, not just the final output. Each run is recorded as one trace showing the question, every step, every Claude call (with inputs, outputs, tokens and time) and every Tavily call (with credits used and any errors). Langfuse also calculates the dollar cost from the token counts. In the evals, scores are attached to the matching trace, so a low score links straight to the step that caused it.

Langfuse is optional: without its keys in `.env`, nothing is recorded and the agent works the same.

## The UI

A simple Streamlit app (`make ui`) shows the same agent in the browser. You pick a profile, the source policy and the limits in the sidebar, then watch the progress live (the plan, each search round, the "enough evidence?" check). The answer shows labelled findings, conflicts and limitations, and you can open any reference to see the passage that was used. The UI is a thin layer over the same code the CLI uses.

## Known limits

- Answers are only as good as what Tavily finds within the limits.
- The quote check confirms that the words and numbers exist in the source. It doesn't fully prove that the source supports the claim's meaning (for example, a correct number attached to the wrong treatment group). The LLM judge measures that in the evals.
- Numbers written in words ("two-thirds") or recomputed by the model aren't compared.
- Two different articles that mention the same trial ID can occasionally be merged as one source.
- The test set is small (10 questions), and the judge is also Claude.
- Answers change from run to run, because web search results change.

## How to improve it

- **Search ClinicalTrials.gov directly** through its API for "ongoing trials" questions, alongside Tavily.
- **Check meaning, not just text:** add a second check that the quoted text really supports the claim.
- **Read more full pages** with Tavily Extract when the budget allows, so answers rely less on snippets.
- **A bigger, more varied test set,** plus a judge from a different model family to avoid Claude grading Claude.
- **Use cheaper models where possible,** such as an open model on Nebius Token Factory for planning, compared in the evals.

## How to scale it

Today the agent runs one question at a time from the CLI or the UI. To serve many users:

- **Put it behind an API** (FastAPI) that streams progress back, so the CLI, the UI and other tools all call the same service.
- **Run several copies behind a load balancer.** Each run is independent, so more copies means more users at once.
- **Add a rate limiter** per user and per team, and a shared limit for Tavily and Anthropic calls, so one heavy user can't use up the API limits for everyone. Each run already has its own credit and time limits. These would add limits across runs.
- **Use a job queue for long research,** so a question can run in the background and the user is notified when it's done.
- **Share the cache** (for example in Redis), so the same search isn't paid for twice across users and copies of the agent.
- **Keep the monitoring:** Langfuse traces and the code-based checks give a clear view of cost, speed and quality per team.

The same setup applies to other fields: a new profile file with its own trusted sites and grading rules, for example legal research or financial filings, with no change to the code.
