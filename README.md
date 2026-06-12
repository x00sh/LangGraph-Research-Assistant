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
- Mistral Small primary with automatic Gemini fallback on transient failures

## Prerequisites

- Python 3.9+
- Jupyter (JupyterLab, classic Notebook, or VS Code notebook extension)
- A [Mistral API key](https://console.mistral.ai/) (primary provider) and a [Google Gemini API key](https://aistudio.google.com/app/apikey) (used as an automatic fallback). Both are needed so the fallback can engage.

## Setup

**1. Clone the repo**

```bash
git clone https://github.com/x00sh/LangGraph.git
cd LangGraph
```

**2. Install dependencies**

Open the notebook and run the first `%pip install` cell:

```bash
pip install langgraph langchain-core langchain-mistralai langchain-google-genai ddgs beautifulsoup4 requests python-dotenv pydantic
```

**3. Configure your API keys**

```bash
cp .env.example .env
# then edit .env and set:
#   MISTRAL_API_KEY=your-key-here   # primary
#   GOOGLE_API_KEY=your-key-here    # fallback
```

**4. Run the notebook**

Open `langgraph-research-assistant.ipynb` and run all cells top to bottom. The final cell invokes the graph on a demo topic and prints the report.

## Usage

```python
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

The notebook uses **Mistral Small as the primary provider with an automatic fallback to Google Gemini**. A `_dual()` helper wires both together so every call first retries Mistral on transient errors, then re-runs the same call on Gemini only if Mistral keeps failing:

```python
from langchain_mistralai import ChatMistralAI
from langchain_google_genai import ChatGoogleGenerativeAI

_mistral = ChatMistralAI(model="mistral-small-latest", temperature=0)   # primary
_gemini  = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)  # fallback

_RETRY = dict(stop_after_attempt=5, wait_exponential_jitter=True)

def _dual(schema=None):
    m = _mistral.with_structured_output(schema) if schema else _mistral
    g = _gemini.with_structured_output(schema) if schema else _gemini
    return m.with_retry(**_RETRY).with_fallbacks([g.with_retry(**_RETRY)])

llm = _dual()   # plain text; pass a Pydantic schema for structured output
```

To swap the primary model, change `mistral-small-latest` (e.g. `ministral-8b-latest` for cheaper, `mistral-medium-latest` for stronger). Keep `temperature=0` on both providers — the routing nodes depend on deterministic structured outputs.

## Project Structure

```
langgraph-research-assistant.ipynb   # complete implementation, architecture diagram, and demo
.env.example                         # API key template
```

There is no package, module layout, build system, or test suite. Iteration happens by re-running notebook cells.
