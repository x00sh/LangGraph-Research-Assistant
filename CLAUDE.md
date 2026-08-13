# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single self-contained Python script, [research-workflow.py](research-workflow.py), implementing a self-correcting research assistant as a LangGraph `StateGraph`. There is no package, module layout, or test suite — all code lives in that one script.

## Running

1. `pip install langgraph langchain-core langchain-google-genai ddgs beautifulsoup4 requests python-dotenv pydantic`
2. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY`. `load_dotenv()` reads it from the script's directory. `.env` is gitignored.
3. `python research-workflow.py`. The `if __name__ == "__main__":` block invokes the graph on a demo `topic` and prints the report.

There is no build, lint, or test command — iteration happens by re-running the script.

## Architecture

The graph implements **two bounded self-correction loops** over a shared `ResearchState` (a `TypedDict`). Each node returns a *partial* state dict that LangGraph merges; routers (the decision diamonds) read counters to gate the loops.

- **Research loop:** `web_search → scrape_sources → extract_facts → fact_check`. The `fact_check_router` sends unverified facts back through `increment_retry → web_search` up to `MAX_RETRIES` (3) times, then `drop_unverified` discards what still failed.
- **Writing loop:** `write_report → hallucination_check`. The `hallucination_router` sends ungrounded claims back through `increment_revision → write_report` up to `MAX_REVISIONS` (3) times, then `strip_ungrounded` deletes the remaining ungrounded sentences before `END`.

Key invariants to preserve when editing:
- **Counters must be initialised in the `invoke` input** (`retry_count: 0`, `revision_count: 0`) or the routers can't gate the loops. The demo also passes `recursion_limit: 50`.
- **Re-research targets only unverified facts.** `extract_facts` keeps already-`verified` facts and replaces the unverified set; `web_search` rewrites the query to focus on unverified fact text when `retry_count > 0`. Don't break this or retries become full re-runs.
- **Loop routing depends on Pydantic structured outputs.** `extract_facts`, `fact_check`, and `hallucination_check` use `llm.with_structured_output(...)` (`ExtractedFacts`, `FactVerdicts`, `GroundingReport`) so node results parse deterministically. Routers branch on those parsed fields (`verified`, `hallucination_flags`). `fact_check` judges every unverified claim in a single batched call (`FactVerdicts` returns one indexed verdict per claim) so a research pass costs one LLM call regardless of fact count.
- The Mermaid diagram in README.md is the spec — keep node names and edges in sync with the `StateGraph` builder section in `research-workflow.py`.

## LLM provider

Gemini-only, no fallback provider. `_flash_lite` (`ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)`) powers `extract_facts`, `fact_check`, and `hallucination_check`; `_flash` (`ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)`) powers `write_report`. The `_with_retry(model, schema=None)` helper applies `.with_structured_output(schema)` when a schema is given, then `.with_retry(stop_after_attempt=5, wait_exponential_jitter=True)` for transient errors — there is no `.with_fallbacks()` chain, so only `GOOGLE_API_KEY` is required. All four LLM objects (`llm`, `facts_llm`, `verdicts_llm`, `grounding_llm`) go through `_with_retry`. When changing models keep `temperature=0` on both so the routing nodes stay deterministic.
