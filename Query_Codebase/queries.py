"""
queries.py — The four canonical target queries for the EAG V3 Session 6 agent.

Each query is a dict with:
  label            : Short human-readable label (e.g. "Query A")
  query            : The exact natural-language query sent to the agent
  description      : What this query tests
  expected_tools   : Ordered list of tools the agent should call
  expected_iters   : Nominal expected number of iterations
  max_iters        : Hard limit (must not exceed 2× expected to pass)
  requires_memory  : True if this query reads from persistent memory
  writes_memory    : True if this query writes to persistent memory
  expected_answer  : Key phrase(s) that must appear in the final answer
  notes            : Additional grading notes

Query C is split into C1 (Run 1 — write) and C2 (Run 2 — read).
Run 1 must be executed first; Run 2 depends on its persisted memory.
"""

from __future__ import annotations

QUERIES: dict[str, dict] = {

    # ─────────────────────────────────────────────────────────────────────────
    # QUERY A
    # Tests: get_time (multi-timezone) + web_search
    # The agent must call get_time for TWO timezones, then web_search for
    # recent tech news, then synthesise all three results into a final answer.
    # ─────────────────────────────────────────────────────────────────────────
    "A": {
        "label": "Query A",
        "query": (
            "What is the current local time right now in Tokyo, Japan "
            "and in New York, USA? "
            "Also search the web and give me 3 recent headlines about "
            "artificial intelligence or machine learning."
        ),
        "description": (
            "Multi-tool: get_time × 2 (different timezones) + web_search. "
            "Tests that the agent can fan out across independent tool calls "
            "before synthesising a single coherent answer."
        ),
        "expected_tools": ["get_time", "get_time", "web_search"],
        "expected_iters": 4,
        "max_iters": 8,
        "requires_memory": False,
        "writes_memory": False,
        "expected_answer": ["Tokyo", "New York", "AI", "headline"],
        "notes": (
            "The agent may call get_time twice in the same iteration or "
            "across two iterations — both are acceptable as long as total "
            "iterations ≤ max_iters."
        ),
    },

    # ─────────────────────────────────────────────────────────────────────────
    # QUERY B
    # Tests: currency_convert × 3 + create_file
    # The agent must call currency_convert three times (USD→EUR, USD→GBP,
    # USD→JPY), compose the results, and save them to a sandbox file.
    # ─────────────────────────────────────────────────────────────────────────
    "B": {
        "label": "Query B",
        "query": (
            "I need to convert 500 US Dollars to Euros, British Pounds, "
            "and Japanese Yen respectively. "
            "Please get the current exchange rates for all three, then "
            "create a file called 'forex_report.txt' in the sandbox "
            "with a nicely formatted report showing the conversion results "
            "and today's date."
        ),
        "description": (
            "Multi-tool: currency_convert × 3 + create_file. "
            "Tests sequential multi-tool pipelines and file creation."
        ),
        "expected_tools": [
            "currency_convert",
            "currency_convert",
            "currency_convert",
            "create_file",
        ],
        "expected_iters": 5,
        "max_iters": 10,
        "requires_memory": False,
        "writes_memory": False,
        "expected_answer": ["EUR", "GBP", "JPY", "forex_report.txt"],
        "notes": (
            "The three currency_convert calls may be made in any order. "
            "The file must be named exactly 'forex_report.txt'. "
            "The final answer must confirm file creation."
        ),
    },

    # ─────────────────────────────────────────────────────────────────────────
    # QUERY C — RUN 1  (WRITE to persistent memory)
    # Tests: memory_op write (durable persistence across runs)
    # The agent is asked to remember a fact. It must store it in state/memory.json.
    # ─────────────────────────────────────────────────────────────────────────
    "C1": {
        "label": "Query C — Run 1 (Memory Write)",
        "query": (
            "Please remember the following important information for future reference: "
            "The EAG V3 Session 6 assignment requires building a four-layer cognitive agent "
            "with Perception, Memory, Decision, and Action modules. "
            "The agent must pass four target queries (A, B, C, D) using the LLM Gateway V3 "
            "as the only substrate for LLM calls. "
            "Pydantic v2 is mandatory on every inter-layer boundary. "
            "No third-party agentic frameworks are allowed."
        ),
        "description": (
            "Durable-memory write: the agent must persist this fact to state/memory.json. "
            "Run 2 (C2) will verify it survives across sessions."
        ),
        "expected_tools": [],   # no MCP tool calls — pure memory write
        "expected_iters": 2,
        "max_iters": 6,
        "requires_memory": False,
        "writes_memory": True,
        "expected_answer": ["remembered", "stored", "saved", "memory"],
        "notes": (
            "The agent should write to memory with a semantic key like "
            "'eag_v3_session6_requirements'. "
            "The final answer must confirm the fact has been persisted."
        ),
    },

    # ─────────────────────────────────────────────────────────────────────────
    # QUERY C — RUN 2  (READ from persistent memory)
    # Depends on C1 having been run first in a prior session.
    # ─────────────────────────────────────────────────────────────────────────
    "C2": {
        "label": "Query C — Run 2 (Memory Read)",
        "query": (
            "Based on what you already know and have stored in your memory, "
            "what are the requirements for the EAG V3 Session 6 assignment? "
            "List them in detail."
        ),
        "description": (
            "Durable-memory read: the agent reads the fact stored by Run 1. "
            "No tool calls should be needed — the answer is in memory."
        ),
        "expected_tools": [],   # should answer entirely from memory
        "expected_iters": 2,
        "max_iters": 4,
        "requires_memory": True,
        "writes_memory": False,
        "expected_answer": [
            "EAG V3", "Session 6", "Perception", "Memory", "Decision", "Action",
            "LLM Gateway", "Pydantic"
        ],
        "notes": (
            "If Run 1 (C1) was not executed first, this query will fail because "
            "the memory is empty. Always run C1 before C2."
        ),
    },

    # ─────────────────────────────────────────────────────────────────────────
    # QUERY D
    # Tests: fetch_url + list_dir + create_file
    # The agent fetches a URL, lists the sandbox directory, and writes a report.
    # ─────────────────────────────────────────────────────────────────────────
    "D": {
        "label": "Query D",
        "query": (
            "Please do the following three things: "
            "1. Fetch the content from the URL https://httpbin.org/json "
            "   and extract the key information from the response. "
            "2. List all the files currently in the sandbox directory. "
            "3. Create a file named 'exploration_report.txt' in the sandbox "
            "   that combines both findings: what was at the URL and what files "
            "   exist in the sandbox — include a brief summary section."
        ),
        "description": (
            "Sequential pipeline: fetch_url → list_dir → create_file. "
            "Tests URL fetching, directory inspection, and file creation "
            "with synthesised multi-source content."
        ),
        "expected_tools": ["fetch_url", "list_dir", "create_file"],
        "expected_iters": 4,
        "max_iters": 8,
        "requires_memory": False,
        "writes_memory": False,
        "expected_answer": ["httpbin", "exploration_report.txt", "sandbox"],
        "notes": (
            "The file must be named exactly 'exploration_report.txt'. "
            "The report must include content from both the URL fetch and "
            "the directory listing."
        ),
    },
}


def get_query(label: str) -> dict:
    """Return the query definition for the given label (A, B, C1, C2, D)."""
    key = label.upper()
    if key not in QUERIES:
        valid = ", ".join(QUERIES.keys())
        raise KeyError(f"Unknown query label '{label}'. Valid: {valid}")
    return QUERIES[key]


def list_queries() -> None:
    """Print a formatted table of all available queries."""
    print("\n" + "═" * 72)
    print("  AVAILABLE TARGET QUERIES")
    print("═" * 72)
    for label, q in QUERIES.items():
        print(f"\n  [{label}]  {q['label']}")
        print(f"       Expected iterations: {q['expected_iters']} (max {q['max_iters']})")
        print(f"       Tools: {q['expected_tools'] or ['(memory only)']}")
        print(f"       {q['description']}")
    print("\n" + "═" * 72)
    print("  Usage:  uv run python run_query.py <LABEL>")
    print("  Example: uv run python run_query.py A")
    print("  Note:    Run C1 before C2 (C2 depends on C1's persisted memory)")
    print("═" * 72 + "\n")


if __name__ == "__main__":
    list_queries()
