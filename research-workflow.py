"""Standalone, Gemini-only port of langgraph-research-assistant.ipynb.

Same self-correcting research assistant graph, but with a single provider
(Gemini) instead of the notebook's Mistral-primary/Gemini-fallback setup.
Requires only GOOGLE_API_KEY. See CLAUDE.md / the notebook for the full
architecture writeup.
"""

from typing import TypedDict

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # reads GOOGLE_API_KEY from .env

# Tuning knobs
MAX_RESULTS = 10       # search results fetched per query
MAX_CHARS = 10000      # max chars kept per scraped page
MAX_RETRIES = 3        # research-loop cap
MAX_REVISIONS = 3      # writing-loop cap
USER_AGENT = "Mozilla/5.0 (compatible; langgraph-research-assistant)"

# Gemini-only: flash-lite for everything except write_report, which uses flash.
_flash_lite = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
_flash = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)

_RETRY = dict(stop_after_attempt=5, wait_exponential_jitter=True)


def _with_retry(model, schema=None):
    """Apply structured output (if a schema is given) plus retry on transient errors."""
    bound = model.with_structured_output(schema) if schema else model
    return bound.with_retry(**_RETRY)


llm = _with_retry(_flash)  # write_report only

# API call counter — reset before each run; printed by the demo block.
_api_call_counts = {"extract_facts": 0, "fact_check": 0, "write_report": 0, "hallucination_check": 0}


# --- State schema + structured-output models ---

class Fact(TypedDict):
    id: str
    text: str
    source_url: str
    verified: bool


class ResearchState(TypedDict, total=False):
    topic: str                       # the research question (required input)
    search_results: list[dict]       # [{title, url, snippet}]
    scraped: dict[str, str]          # url -> cleaned page text
    facts: list[Fact]                # extracted facts, each verified or not
    retry_count: int                 # research-loop counter
    revision_count: int              # writing-loop counter
    report: str                      # current draft
    hallucination_flags: list[str]   # ungrounded claim sentences
    final_report: str                # grounded report returned to the user


class ExtractedFact(BaseModel):
    text: str = Field(description="A single atomic, verifiable statement")
    source_url: str = Field(description="The exact SOURCE_URL this fact came from")

class ExtractedFacts(BaseModel):
    facts: list[ExtractedFact] = Field(default_factory=list)

# fact_check judges every unverified claim in ONE batched call, so the verdict schema
# returns a list keyed by claim index instead of a single verdict per call.
class FactVerdictItem(BaseModel):
    index: int = Field(description="The index number of the claim being judged")
    supported: bool = Field(description="True if the claim is directly supported by its source text")
    reason: str = Field(description="Brief justification")

class FactVerdicts(BaseModel):
    verdicts: list[FactVerdictItem] = Field(default_factory=list)

class GroundingReport(BaseModel):
    ungrounded_claims: list[str] = Field(
        default_factory=list,
        description="Exact report sentences NOT grounded in the verified facts",
    )

facts_llm = _with_retry(_flash_lite, ExtractedFacts)
verdicts_llm = _with_retry(_flash_lite, FactVerdicts)
grounding_llm = _with_retry(_flash_lite, GroundingReport)


# --- Node functions (one per box in the diagram). Each returns a partial state. ---

def web_search(state: ResearchState) -> dict:
    """Query the web for sources. On a retry, focus the query on unverified facts only."""
    topic = state["topic"]
    unverified = [f for f in state.get("facts", []) if not f["verified"]]
    if unverified and state.get("retry_count", 0) > 0:
        focus = "; ".join(f["text"] for f in unverified[:5])
        query = f"{topic} (verify: {focus})"
    else:
        query = topic

    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=MAX_RESULTS):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href") or r.get("url", ""),
                    "snippet": r.get("body", ""),
                })
    except Exception as e:
        print(f"[web_search] search failed: {e}")
    print(f"[web_search] query={query!r} -> {len(results)} results")
    return {"search_results": results}


def scrape_sources(state: ResearchState) -> dict:
    """Fetch & parse content from each result URL (skipping ones already scraped)."""
    scraped = dict(state.get("scraped", {}))
    for item in state.get("search_results", []):
        url = item.get("url")
        if not url or url in scraped:
            continue
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
                tag.decompose()
            text = " ".join(soup.get_text(separator=" ").split())
            scraped[url] = text[:MAX_CHARS]
        except Exception as e:
            print(f"[scrape_sources] skip {url}: {e}")
    print(f"[scrape_sources] {len(scraped)} sources available")
    return {"scraped": scraped}


def extract_facts(state: ResearchState) -> dict:
    """Pull atomic, source-tagged facts from the scraped content.

    Keeps already-verified facts; replaces the unverified set with freshly
    extracted ones (this is what makes re-research target unverified facts only).
    """
    sources = state.get("scraped", {})
    existing = state.get("facts", [])
    verified_existing = [f for f in existing if f["verified"]]
    if not sources:
        return {"facts": verified_existing}

    blocks = [f"SOURCE_URL: {url}\nCONTENT: {text[:4000]}" for url, text in sources.items()]
    context = "\n\n---\n\n".join(blocks)
    prompt = (
        f"You are a research assistant. From the SOURCES below, extract atomic, "
        f"verifiable facts relevant to the topic: {state['topic']!r}.\n"
        f"Each fact must be a single self-contained statement and must cite the exact "
        f"SOURCE_URL it came from. Do NOT invent facts that are not present in the sources.\n\n"
        f"SOURCES:\n{context}"
    )
    _api_call_counts["extract_facts"] += 1
    result = facts_llm.invoke(prompt)
    start = len(verified_existing)
    new_facts = [
        {"id": f"f{start + i}", "text": f.text, "source_url": f.source_url, "verified": False}
        for i, f in enumerate(result.facts)
    ]
    print(f"[extract_facts] extracted {len(new_facts)} new facts "
          f"(kept {len(verified_existing)} already-verified)")
    return {"facts": verified_existing + new_facts}


def fact_check(state: ResearchState) -> dict:
    """Cross-reference all unverified facts against their sources in one batched call.

    Sends each source's text once (deduped) plus the unverified claims indexed, and
    gets back one verdict per claim index. Any claim the model omits stays
    verified=False -- the safe default that simply re-enters the bounded retry loop.
    """
    scraped = state.get("scraped", {})
    facts = state.get("facts", [])

    # Index the unverified facts; already-verified ones are kept untouched.
    pending = [(i, f) for i, f in enumerate(facts) if not f["verified"]]

    verified_by_orig_index = {}
    if pending:
        # Dedupe source texts so each page is sent at most once.
        sources = {}
        for _, f in pending:
            url = f["source_url"]
            if url not in sources:
                sources[url] = scraped.get(url, "")[:6000]

        sources_block = "\n\n".join(
            f"[SOURCE {url}]\n{text}" for url, text in sources.items()
        )
        claims_block = "\n".join(
            f"{j}. (source: {f['source_url']}) {f['text']}"
            for j, (_, f) in enumerate(pending)
        )
        _api_call_counts["fact_check"] += 1
        result = verdicts_llm.invoke(
            f"Sources:\n{sources_block}\n\n"
            f"Claims:\n{claims_block}\n\n"
            f"For EACH numbered claim, decide whether it is directly supported by "
            f"ITS listed source text. Return exactly one verdict per claim, each "
            f"with its claim index. Set supported=true only if the source clearly "
            f"backs the claim."
        )
        by_claim_index = {v.index: bool(v.supported) for v in result.verdicts}
        for j, (orig_i, _) in enumerate(pending):
            verified_by_orig_index[orig_i] = by_claim_index.get(j, False)

    checked = [
        f if f["verified"] else {**f, "verified": verified_by_orig_index.get(i, False)}
        for i, f in enumerate(facts)
    ]
    n_ok = sum(1 for f in checked if f["verified"])
    print(f"[fact_check] {n_ok}/{len(checked)} facts verified")
    return {"facts": checked}


def drop_unverified(state: ResearchState) -> dict:
    """Discard facts that failed verification after the retry budget is spent."""
    facts = state.get("facts", [])
    kept = [f for f in facts if f["verified"]]
    print(f"[drop_unverified] dropped {len(facts) - len(kept)} unverified facts")
    return {"facts": kept}


def write_report(state: ResearchState) -> dict:
    """Compose the report from verified facts; rewrite flagged claims on revision."""
    verified = [f for f in state.get("facts", []) if f["verified"]]
    facts_block = "\n".join(f"- {f['text']} (source: {f['source_url']})" for f in verified)

    revision_note = ""
    flags = state.get("hallucination_flags", [])
    if flags:
        flagged = "\n".join(f"- {c}" for c in flags)
        revision_note = (
            "\n\nThe previous draft contained these UNGROUNDED claims. Rewrite the report "
            "so every sentence is supported by the verified facts above; remove or correct "
            f"these:\n{flagged}"
        )

    prompt = (
        f"Write a concise, well-structured research report on: {state['topic']!r}.\n"
        f"Use ONLY the verified facts below. Cite sources inline as (source: URL). "
        f"Do not add any claim that is not supported by these facts.\n\n"
        f"VERIFIED FACTS:\n{facts_block}{revision_note}"
    )
    _api_call_counts["write_report"] += 1
    report = llm.invoke(prompt).content
    print(f"[write_report] draft = {len(report)} chars (revision {state.get('revision_count', 0)})")
    return {"report": report}


def hallucination_check(state: ResearchState) -> dict:
    """Ground every report claim in the verified fact set; flag the ones that aren't."""
    verified = [f for f in state.get("facts", []) if f["verified"]]
    facts_block = "\n".join(f"- {f['text']}" for f in verified)
    _api_call_counts["hallucination_check"] += 1
    result = grounding_llm.invoke(
        f"VERIFIED FACTS:\n{facts_block}\n\n"
        f"REPORT:\n{state['report']}\n\n"
        f"List the exact sentences in the REPORT that are NOT grounded in the verified facts. "
        f"If every claim is grounded, return an empty list."
    )
    flags = list(result.ungrounded_claims)
    print(f"[hallucination_check] {len(flags)} ungrounded claim(s) found")
    out = {"hallucination_flags": flags}
    if not flags:  # clean -> END
        out["final_report"] = state["report"]
    return out


def strip_ungrounded(state: ResearchState) -> dict:
    """Remove unresolved ungrounded claims from the draft after the revision budget is spent."""
    report = state.get("report", "")
    for claim in state.get("hallucination_flags", []):
        report = report.replace(claim, "")
    report = "\n".join(line for line in report.splitlines() if line.strip())
    print(f"[strip_ungrounded] stripped {len(state.get('hallucination_flags', []))} claim(s)")
    return {"final_report": report, "report": report}


def increment_retry(state: ResearchState) -> dict:
    n = state.get("retry_count", 0) + 1
    print(f"[increment_retry] retry_count -> {n}")
    return {"retry_count": n}


def increment_revision(state: ResearchState) -> dict:
    n = state.get("revision_count", 0) + 1
    print(f"[increment_revision] revision_count -> {n}")
    return {"revision_count": n}


# --- Routers (the two decision diamonds in the diagram) ---

def fact_check_router(state: ResearchState) -> str:
    """{all facts verified?}"""
    has_unverified = any(not f["verified"] for f in state.get("facts", []))
    if not has_unverified:
        return "write_report"                       # all verified
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "increment_retry"                    # unverified & retries left
    return "drop_unverified"                         # unverified & retries exhausted


def hallucination_router(state: ResearchState):
    """{grounded?}"""
    flags = state.get("hallucination_flags", [])
    if not flags:
        return END                                   # clean
    if state.get("revision_count", 0) < MAX_REVISIONS:
        return "increment_revision"                 # hallucinations & revisions left
    return "strip_ungrounded"                         # hallucinations & revisions exhausted


# --- Build & compile the graph ---
builder = StateGraph(ResearchState)

for name, fn in [
    ("web_search", web_search),
    ("scrape_sources", scrape_sources),
    ("extract_facts", extract_facts),
    ("fact_check", fact_check),
    ("increment_retry", increment_retry),
    ("drop_unverified", drop_unverified),
    ("write_report", write_report),
    ("hallucination_check", hallucination_check),
    ("increment_revision", increment_revision),
    ("strip_ungrounded", strip_ungrounded),
]:
    builder.add_node(name, fn)

# Research path
builder.add_edge(START, "web_search")
builder.add_edge("web_search", "scrape_sources")
builder.add_edge("scrape_sources", "extract_facts")
builder.add_edge("extract_facts", "fact_check")

# {all facts verified?}
builder.add_conditional_edges(
    "fact_check",
    fact_check_router,
    {
        "increment_retry": "increment_retry",   # unverified & retries left
        "drop_unverified": "drop_unverified",    # unverified & retries exhausted
        "write_report": "write_report",          # all verified
    },
)
builder.add_edge("increment_retry", "web_search")   # re-research loop
builder.add_edge("drop_unverified", "write_report")

# Writing path
builder.add_edge("write_report", "hallucination_check")

# {grounded?}
builder.add_conditional_edges(
    "hallucination_check",
    hallucination_router,
    {
        "increment_revision": "increment_revision",  # hallucinations & revisions left
        "strip_ungrounded": "strip_ungrounded",       # hallucinations & revisions exhausted
        END: END,                                     # clean
    },
)
builder.add_edge("increment_revision", "write_report")  # rewrite loop
builder.add_edge("strip_ungrounded", END)

app = builder.compile()


if __name__ == "__main__":
    # Counters MUST be initialised so the routers can gate the loops.
    _api_call_counts.update({k: 0 for k in _api_call_counts})
    result = app.invoke(
        {
            "topic": "What are the latest developments in open-source generative AI?",
            "retry_count": 0,
            "revision_count": 0,
        },
        config={"recursion_limit": 50},
    )

    print("\n" + "=" * 80)
    print("FINAL REPORT")
    print("=" * 80)
    print(result.get("final_report") or result.get("report") or "(no report produced)")

    print("\n" + "-" * 80)
    print("Verified facts used:", sum(1 for f in result.get("facts", []) if f["verified"]))
    print("Research retries   :", result.get("retry_count"))
    print("Report revisions   :", result.get("revision_count"))

    print("\nLLM API calls")
    print("-" * 40)
    for fn, count in _api_call_counts.items():
        print(f"  {fn:<22}: {count}")
    print(f"  {'TOTAL':<22}: {sum(_api_call_counts.values())}")
