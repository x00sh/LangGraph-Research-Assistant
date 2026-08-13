# LangGraph Research Assistant

A self-correcting AI research assistant built with LangGraph — it searches the web, verifies facts, writes a report, and checks itself for hallucinations.

## How it works

Given a research topic, the assistant runs two bounded self-correction loops over a shared state:

**Research loop** — the agent queries DuckDuckGo, scrapes and parses the top sources, extracts atomic facts, then batch-verifies every claim against the source text in a single LLM call. If any facts remain unverified and the retry budget allows, it re-searches with a query focused specifically on the failing claims (not a full re-run). After three attempts any still-unverified facts are discarded.

**Writing loop** — once a clean fact set is established, the agent writes a cited report, then runs a grounding check that identifies any sentence not backed by a verified fact. Ungrounded sentences are flagged and the report is rewritten, up to three times. If claims still fail after three revisions they are stripped before the final report is returned.

```mermaid
flowchart TD
    START([__start__]) --> WS[web_search<br/><i>Query web for sources on topic</i>]
    WS --> SC[scrape_sources<br/><i>Fetch & parse content from each URL</i>]
    SC --> EX[extract_facts<br/><i>Pull relevant facts from raw content</i>]
    EX --> FC[fact_check<br/><i>Cross-reference facts against sources</i>]

    FC --> FCD{all facts<br/>verified?}
    FCD -- "unverified facts &<br/>retry_count < 3" --> RT[increment retry_count<br/><i>Re-research unverified facts only</i>]
    RT --> WS
    FCD -- "unverified facts &<br/>retry_count == 3" --> DR[drop_unverified<br/><i>Discard facts that failed 3 checks</i>]
    DR --> WR
    FCD -- "all verified" --> WR[write_report<br/><i>Compose report from verified facts</i>]

    WR --> HC[hallucination_check<br/><i>Ground every claim in fact set</i>]
    HC --> HCD{grounded?}
    HCD -- "hallucinations found &<br/>revision_count < 3" --> RV[increment revision_count<br/><i>Flag ungrounded claims for rewrite</i>]
    RV --> WR
    HCD -- "hallucinations found &<br/>revision_count == 3" --> SB[strip_ungrounded<br/><i>Remove unresolved claims from draft</i>]
    SB --> END
    HCD -- "clean" --> END([__end__<br/>Final report to user])
```

## Features

- Iterative fact-checking with up to 3 retry passes
- Hallucination detection with up to 3 revision passes
- Re-research targets only unverified claims — not a full re-run
- All unverified claims verified in a single batched LLM call per pass
- Inline source citations in the final report
- Deterministic routing via Pydantic structured outputs
- Gemini-only: flash-lite for extraction/verification, flash for writing

## Prerequisites

- Python 3.9+
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)

## Setup

**1. Clone the repo**

```bash
git clone https://github.com/x00sh/LangGraph.git
cd LangGraph
```

**2. Install dependencies**

```bash
pip install langgraph langchain-core langchain-google-genai ddgs beautifulsoup4 requests python-dotenv pydantic
```

**3. Configure your API key**

```bash
cp .env.example .env
# then edit .env and set:
#   GOOGLE_API_KEY=your-key-here
```

**4. Run the script**

```bash
python research-workflow.py
```

The `if __name__ == "__main__":` block invokes the graph on a demo topic and prints the report.

## Usage

`research-workflow.py` already wires this up in its `if __name__ == "__main__":` block, so `python research-workflow.py` is enough to run the demo. To invoke it yourself (e.g. from another script, or with a different topic):

```python
from research_workflow import app

result = app.invoke(
    {
        "topic": "What is LangGraph and what is it used for?",
        "retry_count": 0,      # must be initialised or routers cannot gate the loops
        "revision_count": 0,
    },
    config={"recursion_limit": 50},
)

print(result["final_report"])
print(f"Verified facts : {sum(1 for f in result['facts'] if f['verified'])}")
print(f"Research retries: {result['retry_count']}")
print(f"Report revisions: {result['revision_count']}")
```

To watch each node fire in order, use `.stream()` instead:

```python
for step in app.stream(
    {"topic": "...", "retry_count": 0, "revision_count": 0},
    config={"recursion_limit": 50},
):
    print(list(step.keys()))
```

## LLM Provider

`research-workflow.py` is **Gemini-only** — no fallback provider, so only `GOOGLE_API_KEY` is required. A cheaper model handles extraction/verification, a stronger one handles writing:

```python
from langchain_google_genai import ChatGoogleGenerativeAI

_flash_lite = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)  # extract_facts, fact_check, hallucination_check
_flash      = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)       # write_report

_RETRY = dict(stop_after_attempt=5, wait_exponential_jitter=True)

def _with_retry(model, schema=None):
    bound = model.with_structured_output(schema) if schema else model
    return bound.with_retry(**_RETRY)

llm = _with_retry(_flash)   # plain text; pass a Pydantic schema for structured output
```

To swap models, change `gemini-3.5-flash-lite` / `gemini-3.6-flash`. Keep `temperature=0` on both — the routing nodes depend on deterministic structured outputs.

## Project Structure

```
research-workflow.py   # complete implementation and demo
.env.example            # API key template
```

There is no package, module layout, build system, or test suite. Iteration happens by re-running the script.
