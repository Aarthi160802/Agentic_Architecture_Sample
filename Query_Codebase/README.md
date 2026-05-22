# EAG V3 Session 6 — Four-Layer Cognitive Agent

A modular, production-quality AI agent implementing the **Perception → Memory → Decision → Action** cognitive architecture. All LLM calls are routed through the **LLM Gateway V3**. Tools are accessed via the **MCP stdio server**. Every inter-layer boundary is enforced with **Pydantic v2** typed contracts.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                     agent6.py (Orchestrator)                │
│                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌─────────────────┐ │
│  │ perception.py│   │  decision.py │   │   action.py     │ │
│  │              │   │              │   │                 │ │
│  │ PerceptionIn ├──►│ DecisionIn   ├──►│ ActionInput     │ │
│  │     ▼ LLM   │   │   ▼ LLM     │   │   ▼ MCP/Memory  │ │
│  │ PerceptionOut│   │ DecisionOut  │   │ ActionOutput    │ │
│  └──────────────┘   └──────────────┘   └─────────────────┘ │
│                                                             │
│  ┌──────────────┐   ┌──────────────┐                       │
│  │  memory.py   │   │ mcp_client.py│                       │
│  │ (state/*.json│   │ (stdio→MCP   │                       │
│  │  durable)    │   │  server)     │                       │
│  └──────────────┘   └──────────────┘                       │
└─────────────────────────────────────────────────────────────┘
    │
    ▼ All LLM calls route through:
┌────────────────────────────────────┐
│   LLM Gateway V3  (port 8101)      │
│   llm_gatewayV3/main.py            │
│   Providers: Gemini, Groq, NVIDIA, │
│   Cerebras, OpenRouter, GitHub,    │
│   Ollama                           │
└────────────────────────────────────┘
    │
    ▼ All tools call through:
┌────────────────────────────────────┐
│   MCP Server  (stdio transport)    │
│   mcp_server.py.py                 │
│   Tools: web_search, fetch_url,    │
│   get_time, currency_convert,      │
│   read_file, list_dir, create_file,│
│   update_file, edit_file           │
└────────────────────────────────────┘
```

### Cognitive Loop (per iteration)

1. **Perception** — Classifies the query, identifies required tools and sub-goals, checks if memory already has the answer. Makes one LLM call.
2. **Decision** — Chooses the single best next action (tool call, memory op, or final answer). Makes one LLM call.
3. **Action** — Executes the decision: calls an MCP tool or reads/writes persistent memory. No LLM call.
4. Updates `history` with the full iteration record.
5. Repeats until `is_complete=True` or `max_iterations` reached.

---

## File Structure

```
Query_Codebase/
├── schemas.py          # All Pydantic v2 inter-layer contracts
├── config.py           # Centralised configuration (env var aware)
├── logger_setup.py     # Coloured terminal + rotating file logging
├── queries.py          # Four canonical target query definitions
├── memory.py           # Durable JSON-backed persistent memory
├── llm_client.py       # Async LLM Gateway V3 wrapper
├── mcp_client.py       # Async MCP stdio client
├── perception.py       # Perception cognitive layer
├── decision.py         # Decision cognitive layer
├── action.py           # Action cognitive layer (tool executor)
├── agent6.py           # Main orchestrator + CLI entry point
├── run_query.py        # Thin CLI wrapper
├── pop_validator.py    # Prompt of Prompts (PoP) evaluator
├── pyproject.toml      # uv project definition
├── .env.example        # Environment variable template
├── .gitignore          # Excludes state/, logs/, .env
├── state/              # ← Created at runtime (gitignored)
│   ├── memory.json     # Durable memory (persists across runs)
│   └── sessions/       # One JSON audit file per run
└── logs/               # ← Created at runtime (gitignored)
    └── agent_YYYY-MM-DD_<label>.log
```

---

## Prerequisites

### 1. Install uv
```bash
# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Configure API Keys
```bash
cd Query_Codebase
cp .env.example .env
# Edit .env and fill in your keys:
#   GEMINI_API_KEY   — required for default LLM provider
#   TAVILY_API_KEY   — required for web_search (fallback DDG if missing)
#   Others optional  — groq, nvidia, cerebras, openrouter, github
```

### 3. Install Dependencies
```bash
cd Query_Codebase
uv sync
```

### 4. Install Playwright (for fetch_url tool)
```bash
uv run playwright install chromium
```

### 5. Start the LLM Gateway V3
The agent requires the LLM Gateway V3 running on port 8101.
Open a **separate terminal**:
```bash
cd llm_gatewayV3
pip install -r requirements.txt
python main.py
# Gateway starts at http://localhost:8101
# Dashboard: http://localhost:8101/
```

---

## Running the Four Target Queries

**Important**: All commands must be run from inside the `Query_Codebase/` directory.

```bash
cd Query_Codebase
```

### Query A — Multi-timezone time + web search
```bash
uv run python run_query.py A
```
**Query**: *"What is the current local time in Tokyo, Japan and in New York, USA? Also search the web and give me 3 recent headlines about artificial intelligence or machine learning."*

**Expected tools**: `get_time` (Tokyo), `get_time` (New York), `web_search`
**Expected iterations**: 4 (max 8)
**Expected answer**: Current times in both cities + 3 AI/ML news headlines

---

### Query B — Multi-currency conversion + file creation
```bash
uv run python run_query.py B
```
**Query**: *"Convert 500 US Dollars to Euros, British Pounds, and Japanese Yen. Get current exchange rates for all three, then create a file called 'forex_report.txt' in the sandbox."*

**Expected tools**: `currency_convert` × 3, `create_file`
**Expected iterations**: 5 (max 10)
**Expected answer**: Conversion rates + confirmation that `forex_report.txt` was created

---

### Query C — Durable memory (MUST run C1 before C2)

**Run 1 — Memory Write:**
```bash
uv run python run_query.py C1
```
**Query**: *"Please remember the following important information for future reference: The EAG V3 Session 6 assignment requires building a four-layer cognitive agent..."*

**Expected tools**: None (pure memory write)
**Expected iterations**: 2 (max 4)
**Expected answer**: Confirmation that the fact was stored in persistent memory

**Run 2 — Memory Read (requires C1 to have been run first):**
```bash
uv run python run_query.py C2
```
**Query**: *"Based on what you already know and have stored in your memory, what are the requirements for the EAG V3 Session 6 assignment?"*

**Expected tools**: None (answered entirely from memory)
**Expected iterations**: 2 (max 4)
**Expected answer**: Full recitation of the EAG V3 Session 6 requirements

---

### Query D — URL fetch + directory listing + file creation
```bash
uv run python run_query.py D
```
**Query**: *"Fetch the content from https://httpbin.org/json, list all files in the sandbox directory, and create 'exploration_report.txt' combining both findings."*

**Expected tools**: `fetch_url`, `list_dir`, `create_file`
**Expected iterations**: 4 (max 8)
**Expected answer**: Report combining URL content and directory listing, file creation confirmed

---

## Utility Commands

### List all queries
```bash
uv run python run_query.py --list
```

### Clear memory between attempts
```bash
uv run python run_query.py --clear-memory C1
# or clear manually:
uv run python -c "from memory import make_memory; make_memory().clear()"
```

### Override LLM provider
```bash
uv run python run_query.py A --provider groq
uv run python run_query.py B --provider nvidia
```

### Run PoP (Prompt of Prompts) validator
```bash
uv run python pop_validator.py both
uv run python pop_validator.py perception
uv run python pop_validator.py decision --dump-json
```

### View memory state
```bash
cat state/memory.json
```

### View session audit records
```bash
ls state/sessions/
cat state/sessions/<session_file>.json
```

---

## Pydantic v2 Contracts

Every inter-layer boundary uses typed Pydantic v2 models. No free-form dicts pass between layers.

| Boundary | Input Model | Output Model |
|---|---|---|
| → Perception | `PerceptionInput` | `PerceptionOutput` |
| → Decision | `DecisionInput` | `DecisionOutput` |
| → Action | `ActionInput` | `ActionOutput` |
| → Memory read | `MemoryOperation(op=read)` | raw value via `ActionOutput` |
| → Memory write | `MemoryOperation(op=write)` | `MemoryEntry` |
| Session audit | — | `AgentSession` |
| PoP validation | — | `PopValidationResult` |

---

## Logging

The agent produces detailed, colour-coded terminal output and saves logs to `logs/`.

**Terminal format:**
```
2026-05-21 10:30:15.123  INFO      [AGENT]      ════════════════════
2026-05-21 10:30:15.456  INFO      [PERCEPTION] → Perception [iter=0] query='What is the current...'
2026-05-21 10:30:17.123  INFO      [PERCEPTION] ← done [1234ms] type=multi_step confidence=0.95
2026-05-21 10:30:17.124  INFO      [DECISION]   → Decision [iter=0] query_type=multi_step
2026-05-21 10:30:18.567  INFO      [DECISION]   ← done [1243ms] action=tool_call → get_time
2026-05-21 10:30:18.568  INFO      [ACTION]     → Action [iter=0] type=tool_call
2026-05-21 10:30:19.100  INFO      [MCP]        MCP ← get_time [532ms] result_type=dict
2026-05-21 10:30:19.101  INFO      [ACTION]     ✓ Action done [533ms] tool=get_time success=True
```

**Log files**: `logs/agent_YYYY-MM-DD_<label>.log` — rotates at 10 MB, keeps 7 backups.

---

## Perception Prompt (perception_v1)

```
You are the Perception module of a multi-layer cognitive AI agent.
Your sole responsibility is to analyse the user's query in context and
produce a precise, structured JSON understanding of what needs to be done.

You examine three inputs simultaneously:
  1. The raw user query — what the user is literally asking
  2. The conversation history — what the agent has already done
  3. The memory snapshot — facts persisted across previous sessions

=== AVAILABLE MCP TOOLS ===
  • web_search(query, max_results=5)
  • fetch_url(url, timeout=20)
  • get_time(timezone)
  • currency_convert(amount, from_currency, to_currency)
  • read_file(path)
  • list_dir(path=".")
  • create_file(path, content)
  • update_file(path, content)
  • edit_file(path, find, replace, replace_all=False)

=== CLASSIFICATION RULES ===
  "factual" / "computational" / "memory_store" / "memory_retrieve"
  "multi_step" / "file_operation" / "web_research"

=== SUBGOAL RULES ===
  Each subgoal = one atomic action (one tool call / one memory op / synthesis)
  Order correctly; mark completed from history; set is_answerable_from_memory
  if memory already has the answer.

Respond ONLY with a valid JSON object matching the PerceptionOutput schema.
```

**PoP Validation JSON** (perception_v1):
```json
{
  "prompt_id": "perception_v1",
  "layer": "perception",
  "validation_timestamp": "2026-05-21T00:00:00Z",
  "overall_score": 9.1,
  "criteria": {
    "clarity":           {"score": 9.5, "note": "Precise and unambiguous; role clearly scoped"},
    "schema_alignment":  {"score": 9.5, "note": "All PerceptionOutput fields explained"},
    "tool_coverage":     {"score": 9.5, "note": "All 9 MCP tools with signatures"},
    "anti_patterns":     {"score": 9.0, "note": "No regex; JSON schema enforced"},
    "boundary_handling": {"score": 8.5, "note": "Memory-answerable case covered"},
    "subgoal_quality":   {"score": 9.0, "note": "Atomicity and ordering rules defined"},
    "completeness":      {"score": 9.0, "note": "Classification rules comprehensive"}
  },
  "issues": [
    "No few-shot example included",
    "Confidence thresholds not numerically defined"
  ],
  "recommendations": [
    "Add concrete PerceptionOutput example for multi_step query",
    "Define confidence=1.0 as unambiguous; 0.5 as ambiguous"
  ],
  "validation_passed": true
}
```

---

## Decision Prompt (decision_v1)

```
You are the Decision module of a multi-layer cognitive AI agent.
Your sole responsibility is to examine all available context and decide
the single best next action to make progress toward the user's query.

You choose EXACTLY ONE of three action types:
  • "tool_call"    — Call an MCP tool to gather missing information
  • "memory_op"    — Read, write, or delete a persistent memory entry
  • "final_answer" — Synthesise all gathered info into the complete answer

=== DECISION PRIORITY ORDER ===
  1. If is_answerable_from_memory=true AND memory has the answer → FINAL ANSWER
  2. If query_type is "memory_store" → WRITE to memory → next: FINAL ANSWER
  3. If pending subgoals → NEXT TOOL CALL (in subgoal order)
  4. If all subgoals done → FINAL ANSWER
  5. If iteration >= (max_iterations - 2) → FINAL ANSWER (synthesise)

=== TOOL CALL RULES ===
  Never repeat same tool+args (check history). Use exact ISO-3 currency codes.
  Use full IANA timezone names. Compose full file content before create_file.

=== FINAL ANSWER RULES ===
  Thorough; include all gathered data; markdown formatting; confirm filenames.

Respond ONLY with a valid JSON object matching the DecisionOutput schema.
```

**PoP Validation JSON** (decision_v1):
```json
{
  "prompt_id": "decision_v1",
  "layer": "decision",
  "validation_timestamp": "2026-05-21T00:00:00Z",
  "overall_score": 9.3,
  "criteria": {
    "clarity":             {"score": 9.5, "note": "Three action types precisely defined"},
    "schema_alignment":    {"score": 9.5, "note": "All DecisionOutput fields explained"},
    "loop_convergence":    {"score": 9.5, "note": "No-repeat rule; max-iter escape hatch"},
    "priority_ordering":   {"score": 9.5, "note": "5-step priority eliminates ambiguity"},
    "memory_integration":  {"score": 9.0, "note": "Read and write both covered"},
    "final_answer_quality":{"score": 9.0, "note": "Completeness requirements explicit"},
    "error_handling":      {"score": 8.5, "note": "Max-iter escape handles degenerate loops"}
  },
  "issues": [
    "No explicit handling for tool errors in history",
    "No guidance for conflicting tool results"
  ],
  "recommendations": [
    "Add: if tool returned error, try alternative approach",
    "Add: prefer most recent result if tools conflict"
  ],
  "validation_passed": true
}
```

---

## Terminal Output Examples

### Query A — Sample terminal output
```
════════════════════════════════════════════════════════════════════════
  EAG V3 Session 6 Agent  |  Query A  |  Session abc12345
════════════════════════════════════════════════════════════════════════
[AGENT]      Query: What is the current local time in Tokyo...
[AGENT]      Config: provider=gemini | max_iter=8 | gateway=http://localhost:8101
[AGENT]      ✓ Gateway reachable at http://localhost:8101
[AGENT]      Memory is empty (first run or cleared state)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ITERATION 1 / 8
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[PERCEPTION] → Perception [iter=0] query='What is the current local...'
[PERCEPTION] ← done [1247ms] type=multi_step confidence=0.98
[DECISION]   → Decision [iter=0] query_type=multi_step
[DECISION]   ← done [892ms] action=tool_call → get_time({timezone: Asia/Tokyo})
[ACTION]     → Action [iter=0] type=tool_call
[MCP]        MCP → get_time({"timezone": "Asia/Tokyo"})
[MCP]        MCP ← get_time [412ms] result_type=dict
[ACTION]     ✓ Action done [413ms] tool=get_time success=True

... (iterations 2-4) ...

★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
  ✓ FINAL ANSWER
★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
  ## Current Times
  - Tokyo (JST, Asia/Tokyo): Wednesday, 21 May 2026 23:30:15 JST (+9h)
  - New York (EDT, America/New_York): Wednesday, 21 May 2026 10:30:15 EDT (-4h)

  ## Recent AI/ML Headlines
  1. "Google DeepMind announces Gemini 2.5 Ultra..." — The Verge
  2. "OpenAI releases GPT-5 with reasoning improvements..." — TechCrunch
  3. "Meta's LLaMA 4 benchmark results released..." — Wired

════════════════════════════════════════════════════════════════════════
  RESULT: Query A
════════════════════════════════════════════════════════════════════════
  Status:     complete
  Iterations: 4 / 8
  Duration:   18.3s
  LLM calls:  8
  Tool calls: 3
════════════════════════════════════════════════════════════════════════
```

---

## Design Decisions

### Why ReAct-style loop?
Each iteration calls Perception then Decision, giving the LLM full context of everything that has happened. This allows graceful adaptation when tool calls return unexpected results.

### Why structured output (response_format) instead of regex?
The LLM Gateway V3 supports `response_format` with JSON Schema, which enforces the schema at the provider level. Combined with Pydantic v2 validation on receipt, this guarantees no raw strings cross layer boundaries.

### Why separate Perception and Decision?
Perception is *descriptive* (what is this query?); Decision is *prescriptive* (what to do next?). Separating them allows different providers (fast/cheap for perception, powerful for decision) and makes each layer independently testable.

### Why a persistent MCPClient session?
Starting a new subprocess for each tool call would be prohibitively slow (crawl4ai alone takes ~3s to initialise Chromium). A single session is kept alive for the entire agent run.

### Why file-backed memory?
SQLite adds complexity for a simple key-value store. A JSON file is transparent, inspectable, and easily cleared between attempts (`state/` is excluded from git).

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `Gateway is not reachable` | Start llm_gatewayV3: `cd llm_gatewayV3 && python main.py` |
| `MCP server failed to start` | Check `MCP_SERVER_PATH` in `.env`; verify mcp package installed |
| `Structured output failed` | Try `--provider groq` or `--provider nvidia` |
| `Query C2 returns empty memory` | Run `C1` first; check `state/memory.json` |
| `crawl4ai` import error | Run `uv run playwright install chromium` |
| Exceeds max iterations | Lower `TEMPERATURE`, check gateway is using correct provider |
