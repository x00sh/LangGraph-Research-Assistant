# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single self-contained Jupyter notebook, [langgraph-research-assistant.ipynb](langgraph-research-assistant.ipynb), implementing a self-correcting research assistant as a LangGraph `StateGraph`. There is no package, module layout, or test suite — all code, the architecture diagram (Mermaid), and the demo run live in that one notebook.

## Running

1. Run the `%pip install` cell once (installs `langgraph langchain-core langchain-mistralai langchain-google-genai ddgs beautifulsoup4 requests python-dotenv pydantic`).
2. Copy `.env.example` to `.env` and set both `MISTRAL_API_KEY` (primary) and `GOOGLE_API_KEY` (fallback). `load_dotenv()` reads them from the notebook's directory. `.env` is gitignored.
3. Run all cells top to bottom. The final cell invokes the graph on a demo `topic` and prints the report.

There is no build, lint, or test command — iteration happens by re-running cells.

## Architecture

The graph implements **two bounded self-correction loops** over a shared `ResearchState` (a `TypedDict`). Each node returns a *partial* state dict that LangGraph merges; routers (the decision diamonds) read counters to gate the loops.

- **Research loop:** `web_search → scrape_sources → extract_facts → fact_check`. The `fact_check_router` sends unverified facts back through `increment_retry → web_search` up to `MAX_RETRIES` (3) times, then `drop_unverified` discards what still failed.
- **Writing loop:** `write_report → hallucination_check`. The `hallucination_router` sends ungrounded claims back through `increment_revision → write_report` up to `MAX_REVISIONS` (3) times, then `strip_ungrounded` deletes the remaining ungrounded sentences before `END`.

Key invariants to preserve when editing:
- **Counters must be initialised in the `invoke` input** (`retry_count: 0`, `revision_count: 0`) or the routers can't gate the loops. The demo also passes `recursion_limit: 50`.
- **Re-research targets only unverified facts.** `extract_facts` keeps already-`verified` facts and replaces the unverified set; `web_search` rewrites the query to focus on unverified fact text when `retry_count > 0`. Don't break this or retries become full re-runs.
- **Loop routing depends on Pydantic structured outputs.** `extract_facts`, `fact_check`, and `hallucination_check` use `llm.with_structured_output(...)` (`ExtractedFacts`, `FactVerdicts`, `GroundingReport`) so node results parse deterministically. Routers branch on those parsed fields (`verified`, `hallucination_flags`). `fact_check` judges every unverified claim in a single batched call (`FactVerdicts` returns one indexed verdict per claim) so a research pass costs one LLM call regardless of fact count.
- The Mermaid diagram in the first markdown cell is the spec — keep node names and edges in sync with the `StateGraph` builder cell.

## LLM provider

Primary is Mistral Small (`ChatMistralAI(model="mistral-small-latest", temperature=0)`) with **automatic runtime fallback to Google Gemini** (`ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)`). The `_dual(schema=None)` helper composes the fallback: each LLM object is `mistral.with_retry(...).with_fallbacks([gemini.with_retry(...)])`, so a call first retries Mistral on transient 429/503s and only re-runs on Gemini once those retries are exhausted. Both `MISTRAL_API_KEY` and `GOOGLE_API_KEY` must be set. All four LLM objects (`llm`, `facts_llm`, `verdicts_llm`, `grounding_llm`) are built via `_dual` so the fallback applies uniformly. When changing models keep `temperature=0` on both providers so the routing nodes stay deterministic.
