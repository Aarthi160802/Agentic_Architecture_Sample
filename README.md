# EAG V3 — Session 6: Four-Layer Cognitive Agent

A production-grade agentic system built for EAG V3 Session 6. It implements a **ReAct-style cognitive loop** with four independently typed layers (Perception → Decision → Action → Memory), routes all LLM calls through a self-hosted **LLM Gateway V3**, and executes real-world tools via a **Model Context Protocol (MCP) stdio server**.

The system must successfully complete five benchmark queries (A, B, C1, C2, D) without any third-party agentic framework.

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Components](#components)
   - [LLM Gateway V3](#llm-gateway-v3)
   - [MCP Server](#mcp-server)
   - [Cognitive Agent (Agent 6)](#cognitive-agent-agent-6)
3. [Cognitive Layers](#cognitive-layers)
4. [Target Queries](#target-queries)
5. [Memory System](#memory-system)
6. [Prompt-of-Prompts (PoP) Validator](#prompt-of-prompts-pop-validator)
7. [Installation & Setup](#installation--setup)
8. [Configuration Reference](#configuration-reference)
9. [Running the System](#running-the-system)
10. [Provider Rate Limits](#provider-rate-limits)
11. [Project Structure](#project-structure)

---

## System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                         User / CLI                                     │
│               uv run python run_query.py A|B|C1|C2|D                  │
└─────────────────────────────┬──────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      Agent 6  (agent6.py)                               │
│                                                                         │
│  For each iteration (max_iterations):                                   │
│                                                                         │
│   ┌───────────┐    PerceptionOutput    ┌────────────┐                  │
│   │ PERCEPTION│ ─────────────────────▶ │  DECISION  │                  │
│   │(LLM call) │                        │ (LLM call) │                  │
│   └───────────┘                        └─────┬──────┘                  │
│         ▲                                    │ DecisionOutput           │
│         │  history + memory_snapshot         ▼                         │
│         │                             ┌────────────┐                   │
│         └─────────────────────────────│   ACTION   │                   │
│                                       │(no LLM)    │                   │
│                                       └─────┬──────┘                   │
│                                             │ ActionOutput              │
│                                    ┌────────▼────────┐                 │
│                                    │     MEMORY       │                 │
│                                    │ (state/memory.json)│               │
│                                    └────────────────── ┘                │
└─────────────┬──────────────────────────────────────────────────────────┘
              │                             │
              │ HTTP POST /v1/chat           │ stdio subprocess
              ▼                             ▼
┌──────────────────────────┐    ┌─────────────────────────────────────┐
│    LLM Gateway V3        │    │         MCP Server                  │
│  (FastAPI · port 8101)   │    │       (mcp_server.py)               │
│                          │    │                                     │
│  • Provider routing      │    │  9 tools:                           │
│  • Rate limit tracking   │    │  web_search · fetch_url · get_time  │
│  • Structured output     │    │  currency_convert · read_file       │
│  • Response caching      │    │  list_dir · create_file             │
│  • SQLite usage DB       │    │  update_file · edit_file            │
│  • Dashboard UI          │    │                                     │
│                          │    │  Sandbox: ./sandbox/                │
│  Providers:              │    │  Web search: Tavily + DDG fallback  │
│  Gemini / Groq /         │    │  URL fetch: crawl4ai (headless)     │
│  OpenRouter / NVIDIA /   │    └─────────────────────────────────────┘
│  Cerebras / GitHub /     │
│  Ollama                  │
└──────────────────────────┘
```

All inter-layer data transfer uses **Pydantic v2 models** — no raw dicts, no regex parsing of LLM output.

---

## Components

### LLM Gateway V3

**Location:** `llm_gatewayV3/`

A FastAPI service that acts as the single LLM substrate for the entire system. No layer in the agent calls a provider SDK directly.

**Key features:**

| Feature | Details |
|---|---|
| **Multi-provider routing** | Tries providers in priority order: Gemini → Groq → NVIDIA → Cerebras → OpenRouter → GitHub → Ollama |
| **Tier-based routing** | TINY requests (< 1000 tokens) → fast small models; LARGE → long-context models (Gemini) |
| **Rate limit tracking** | Per-provider RPM, RPD, TPM tracking with automatic cooldown |
| **Structured output** | JSON Schema enforcement — agents always get back valid typed JSON |
| **Semantic caching** | Gemini caching for repeated prompt prefixes (saves quota) |
| **SQLite usage log** | Every call logged to `gateway_v3.db` for cost tracking and replay |
| **Web dashboard** | `GET /` → `static/dashboard.html` with live usage stats |
| **Health endpoint** | `GET /health` returns provider availability status |
| **Failover** | If a provider returns 4xx/5xx, automatically retries with the next provider |

**Supported providers and their shortcuts:**

```
gemini / g / gem      →  Google Gemini (default: gemini-2.5-flash-lite)
groq / gr             →  Groq (default: llama-3.1-8b-instant)
nvidia / n / nv       →  NVIDIA NIM
cerebras / c / cer    →  Cerebras
openrouter / or / opr →  OpenRouter
github / gh / ghb     →  GitHub Models
ollama / o / oll      →  Local Ollama (no key required)
```

**API:**

```http
POST /v1/chat
Content-Type: application/json

{
  "messages": [{"role": "user", "content": "Hello"}],
  "provider": "gemini",           // optional — gateway picks best if omitted
  "response_format": { ... },     // optional JSON Schema for structured output
  "temperature": 0.1,
  "max_tokens": 1024
}
```

---

### MCP Server

**Location:** `mcp_server.py`

A **Model Context Protocol** server using stdio transport. The agent launches it as a subprocess and communicates with it over stdin/stdout using the official `mcp` Python library.

**9 available tools:**

| Tool | Signature | Description |
|---|---|---|
| `web_search` | `(query, max_results=5)` | Search the internet via Tavily (primary) or DuckDuckGo (fallback). Hard-capped at 5 results. |
| `fetch_url` | `(url, timeout=20)` | Fetch and parse a webpage as clean Markdown using crawl4ai (headless Chromium). |
| `get_time` | `(timezone)` | Return current time in any IANA timezone (e.g. `"Asia/Tokyo"`). Requires `tzdata` on Windows. |
| `currency_convert` | `(amount, from_currency, to_currency)` | Live exchange rate conversion using ISO-3 currency codes (e.g. `USD`, `EUR`, `JPY`). |
| `read_file` | `(path)` | Read a UTF-8 file from the sandbox directory. |
| `list_dir` | `(path=".")` | List contents of a sandbox directory. |
| `create_file` | `(path, content)` | Create a new file in the sandbox (fails if already exists). |
| `update_file` | `(path, content)` | Overwrite an existing sandbox file. |
| `edit_file` | `(path, find, replace, replace_all=False)` | Find-and-replace text inside a sandbox file. |

**Security:** All file tools are sandboxed under `./sandbox/`. Path traversal (e.g. `../../etc/passwd`) raises a `ValueError` before any disk access.

**Search quota:** Tavily usage is tracked in `usage.json` with monthly rollover and a soft cap of 950/1000 calls. DuckDuckGo is used automatically when the cap is approached.

---

### Cognitive Agent (Agent 6)

**Location:** `Query_Codebase/`

The agent is a pure Python async application (no LangChain, no AutoGen, no CrewAI). It wires four cognitive modules into a ReAct loop with a hard `max_iterations` ceiling.

**Key files:**

| File | Role |
|---|---|
| `agent6.py` | Main loop orchestrator — wires all four layers |
| `perception.py` | Perception layer — one LLM call, returns `PerceptionOutput` |
| `decision.py` | Decision layer — one LLM call, returns `DecisionOutput` |
| `action.py` | Action layer — executes tool calls and memory ops (no LLM) |
| `memory.py` | Persistent memory — thread-safe JSON store |
| `schemas.py` | All Pydantic v2 contracts for every inter-layer boundary |
| `llm_client.py` | Async HTTP wrapper around LLM Gateway V3 |
| `mcp_client.py` | Async stdio MCP client — manages server subprocess lifecycle |
| `config.py` | Centralised config from environment variables |
| `queries.py` | The five benchmark query definitions |
| `run_query.py` | CLI entrypoint |
| `logger_setup.py` | Structured logging with Rich terminal output |
| `pop_validator.py` | Prompt-of-Prompts quality evaluator |

---

## Cognitive Layers

### 1. Perception

**File:** `perception.py`

Receives the raw user query + full conversation history + current memory snapshot. Makes exactly **one LLM call** and returns a `PerceptionOutput` with:

- `query_type` — semantic classification: `factual`, `computational`, `memory_store`, `memory_retrieve`, `multi_step`, `file_operation`, `web_research`
- `intent` — one precise action-oriented sentence stating what the user wants
- `required_tools` — ordered list of MCP tool names needed
- `subgoals` — ordered list of string sub-tasks the agent must complete
- `completed_subgoals` — sub-tasks already completed (from history)
- `memory_keys_to_check` — relevant keys to load from persistent memory
- `answerable_from_memory` — boolean: can the query be answered without any tool calls?
- `confidence` — float 0–1: how confident the classification is
- `reasoning` — short explanation of the classification

**Optimisation:** Perception is only called once (on iteration 0). Subsequent iterations reuse the cached `PerceptionOutput` and update `completed_subgoals` from the history, saving ~1,350 tokens per iteration.

---

### 2. Decision

**File:** `decision.py`

Given the `PerceptionOutput`, full history, and memory snapshot, makes exactly **one LLM call** and returns a `DecisionOutput` specifying the next action. Chooses exactly one of:

| `action_type` | When chosen | Fields populated |
|---|---|---|
| `tool_call` | Tool results are still needed | `tool_call.tool_name`, `tool_call.arguments` |
| `memory_op` | Reading or writing persistent memory | `memory_op.operation`, `memory_op.key`, `memory_op.value` |
| `final_answer` | All information gathered, or iteration limit approaching | `final_answer` (markdown string) |

**Loop convergence guarantees:**
- Explicit `iteration / max_iterations` context in every prompt
- Prohibition on repeating the same tool with the same arguments
- Forced `final_answer` when all subgoals are marked complete
- Forced `final_answer` when `iteration >= max_iterations - 1`

---

### 3. Action

**File:** `action.py`

The only layer with **side effects**. No LLM calls. Routes the `DecisionOutput` to:

- **MCP tool call** → sends call to `MCPClient` → returns structured `ActionOutput`
- **Memory write** → calls `MemoryManager.write(key, value)` → persisted to disk immediately
- **Memory read** → calls `MemoryManager.read(key)` → loads freshest version from disk
- **Final answer** → no-op (the agent loop handles extraction)

Returns an `ActionOutput` with: `result`, `observation` (human-readable summary for the next iteration's LLM context), `success`, and `elapsed_seconds`.

---

### 4. Memory

**File:** `memory.py`

Thread-safe, file-backed key-value store. Every write is immediately flushed to `state/memory.json`. Every read loads from disk, ensuring cross-process consistency between separate runs (critical for Query C).

**`MemoryEntry` schema (Pydantic v2):**

```python
class MemoryEntry(BaseModel):
    key: str                    # snake_case semantic identifier
    value: Any                  # arbitrary JSON-serialisable value
    tags: list[str]             # optional classification tags
    created_at: str             # ISO 8601 UTC
    updated_at: str             # ISO 8601 UTC
    access_count: int           # how many times this entry has been read
```

**API:**

```python
mem = MemoryManager(state_dir=Path("state"))
mem.write("my_key", {"fact": "value"}, tags=["important"])
value = mem.read("my_key")
snap  = mem.snapshot()   # dict[key → value] — passed to LLM as context
```

---

## Target Queries

Five benchmark queries test different agent capabilities:

### Query A — Multi-tool Fan-out
```
"What is the current local time right now in Tokyo, Japan and in New York, USA?
 Also search the web and give me 3 recent headlines about AI or machine learning."
```
- **Tools:** `get_time` × 2, `web_search`
- **Tests:** parallel independent tool calls across different domains
- **Max iterations:** 8

---

### Query B — Sequential Pipeline + File Creation
```
"Convert 500 USD to Euros, British Pounds, and Japanese Yen. Get current exchange
 rates for all three, then create a file called 'forex_report.txt' in the sandbox
 with a nicely formatted report and today's date."
```
- **Tools:** `currency_convert` × 3, `create_file`
- **Tests:** sequential multi-tool pipeline, data synthesis, file creation
- **Expected answer contains:** EUR amount, GBP amount, JPY amount, `forex_report.txt`
- **Max iterations:** 10

---

### Query C1 — Durable Memory Write
```
"Please remember the following: The EAG V3 Session 6 assignment requires building
 a four-layer cognitive agent with Perception, Memory, Decision, and Action modules..."
```
- **Tools:** none (pure `memory_op` write)
- **Tests:** the agent stores structured information to `state/memory.json`
- **Expected answer:** confirms data was stored and is persistent
- **Max iterations:** 6

---

### Query C2 — Cross-session Memory Read
```
"Based on what you already know and have stored in your memory, what are the
 requirements for the EAG V3 Session 6 assignment? List them in detail."
```
- **Tools:** none (answers entirely from memory loaded at startup)
- **Tests:** memory survives across separate process executions
- **Requires:** C1 to have been run first (in a prior or current session)
- **Max iterations:** 4

---

### Query D — URL Fetch + Directory + File Synthesis
```
"1. Fetch content from https://httpbin.org/json and extract key information.
 2. List all files in the sandbox directory.
 3. Create 'exploration_report.txt' combining both findings with a summary."
```
- **Tools:** `fetch_url`, `list_dir`, `create_file`
- **Tests:** URL fetching with headless Chromium, directory inspection, multi-source synthesis
- **Max iterations:** 8

---

## Memory System

The persistent memory is the mechanism that makes Query C work. Memory persists across separate process executions by writing immediately to disk on every `write()` call.

**File location:** `Query_Codebase/state/memory.json`

**Format:**
```json
{
  "entries": {
    "eag_v3_requirements": {
      "key": "eag_v3_requirements",
      "value": "The EAG V3 Session 6 assignment requires...",
      "tags": ["assignment", "requirements"],
      "created_at": "2026-05-23T10:00:00+00:00",
      "updated_at": "2026-05-23T10:00:00+00:00",
      "access_count": 3
    }
  },
  "last_updated": "2026-05-23T10:00:00+00:00"
}
```

**Clearing memory:**
```powershell
uv run python run_query.py --clear A    # clear memory, then run Query A
```

---

## Prompt-of-Prompts (PoP) Validator

**File:** `Query_Codebase/pop_validator.py`

A meta-evaluation tool that uses the LLM Gateway to assess the quality of the Perception and Decision prompts against a structured rubric. This validates that prompt changes don't degrade agent behaviour before running expensive benchmark queries.

**Evaluation criteria (each scored 0–10):**

| Criterion | What it checks |
|---|---|
| `clarity` | Instructions are precise, unambiguous, and specific |
| `schema_alignment` | Every field of the output schema is explained |
| `tool_coverage` | All 9 MCP tools are listed with signatures |
| `anti_patterns` | No regex, no free-form dicts, no vague instructions |
| `boundary_handling` | Edge cases (empty memory, empty history) are handled |
| `loop_convergence` | Decision prompt prevents infinite loops |
| `completeness` | Every required field has a clear generation rule |

**Usage:**
```powershell
cd Query_Codebase
uv run python pop_validator.py perception      # validate Perception prompt
uv run python pop_validator.py decision        # validate Decision prompt
uv run python pop_validator.py --both          # validate both
uv run python pop_validator.py --dump-json     # output full JSON scores
```

---

## Installation & Setup

### Prerequisites

- Python 3.11+ (tested on 3.13.5)
- [uv](https://docs.astral.sh/uv/) package manager
- API keys for at least one LLM provider (Gemini recommended — 1M TPM free tier)
- Playwright (for `fetch_url` headless crawling)

### Step 1 — Install LLM Gateway V3 dependencies

```powershell
cd llm_gatewayV3
pip install -r requirements.txt
```

### Step 2 — Configure environment variables

Edit `Assignment-6-Session_Codebase/.env` (used by both the gateway and MCP server):

```ini
# Primary LLM provider — Gemini free tier: ~1M TPM
GEMINI_API_KEY=your-real-gemini-key-here
GEMINI_MODEL=gemini-2.5-flash-lite

# Backup provider
GROQ_API_KEY=your-groq-key-here
GROQ_MODEL=llama-3.1-8b-instant

# Web search (Tavily)
TAVILY_API_KEY=your-tavily-key-here

# Other providers (optional)
OPENROUTER_API_KEY=your-openrouter-key-here
OPENROUTER_MODEL=google/gemma-3-27b-it:free
```

### Step 3 — Install agent dependencies

```powershell
cd Query_Codebase
uv sync                          # installs all deps into .venv
uv add tzdata                    # required on Windows for IANA timezone support
uv run playwright install chromium   # required for fetch_url tool
```

### Step 4 — Configure agent environment

Edit `Query_Codebase/.env`:

```ini
DEFAULT_PROVIDER=gemini
PERCEPTION_PROVIDER=gemini
DECISION_PROVIDER=gemini
MCP_SERVER_PATH=../mcp_server.py
LLM_GATEWAY_URL=http://localhost:8101
MAX_ITERATIONS=12
TEMPERATURE=0.1
MAX_TOKENS_PERCEPTION=1024
MAX_TOKENS_DECISION=2048
STATE_DIR=state
LOGS_DIR=logs
LOG_LEVEL=DEBUG
LOG_TO_FILE=true
```

---

## Configuration Reference

### `Assignment-6-Session_Codebase/.env` (Gateway + MCP)

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `GROQ_API_KEY` | — | Groq API key |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model name |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `OPENROUTER_MODEL` | `google/gemma-3-27b-it:free` | OpenRouter model |
| `TAVILY_API_KEY` | — | Tavily search API key |
| `GATEWAY_V3_PORT` | `8101` | Port the gateway listens on |
| `LLM_ORDER` | `ollama,gemini,nvidia,...` | Provider fallback order |

### `Query_Codebase/.env` (Agent)

| Variable | Default | Description |
|---|---|---|
| `LLM_GATEWAY_URL` | `http://localhost:8101` | Gateway base URL |
| `DEFAULT_PROVIDER` | `openrouter` | Provider for all LLM calls |
| `PERCEPTION_PROVIDER` | `DEFAULT_PROVIDER` | Provider override for Perception layer |
| `DECISION_PROVIDER` | `DEFAULT_PROVIDER` | Provider override for Decision layer |
| `MAX_ITERATIONS` | `12` | Global maximum iterations per query |
| `TEMPERATURE` | `0.1` | LLM temperature (low = deterministic) |
| `MAX_TOKENS_PERCEPTION` | `1024` | Token budget for Perception responses |
| `MAX_TOKENS_DECISION` | `2048` | Token budget for Decision responses |
| `MCP_SERVER_PATH` | `../mcp_server.py` | Path to MCP server script |
| `STATE_DIR` | `state` | Directory for memory.json and sessions |
| `LOGS_DIR` | `logs` | Directory for log files |
| `LOG_LEVEL` | `DEBUG` | Logging verbosity |
| `LOG_TO_FILE` | `true` | Whether to write logs to disk |

---

## Running the System

### 1. Start the LLM Gateway V3

```powershell
cd llm_gatewayV3
uvicorn main:app --port 8101 --reload
```

Verify it's running: `GET http://localhost:8101/health`
View dashboard: `GET http://localhost:8101/`

### 2. Run individual queries

Open a second terminal in `Query_Codebase/`:

```powershell
cd Query_Codebase

uv run python run_query.py A       # Time + AI headlines
uv run python run_query.py B       # Currency conversion + file
uv run python run_query.py C1      # Memory write (run first)
uv run python run_query.py C2      # Memory read (requires C1)
uv run python run_query.py D       # URL fetch + dir + file
```

**List all available queries:**
```powershell
uv run python run_query.py --list
```

**Clear memory before a run:**
```powershell
uv run python run_query.py --clear C1
```

### 3. Session logs

Every run saves a full session audit to `Query_Codebase/state/sessions/<session_id>.json` containing every iteration's Perception, Decision, and Action outputs.

Live logs are written to `Query_Codebase/logs/` (one file per run, with timestamp).

---

## Provider Rate Limits

The gateway tracks these limits per provider and automatically routes around exhausted providers:

| Provider | RPM | RPD | TPM | Notes |
|---|---|---|---|---|
| Gemini | 15 | 1,000 | 250,000 | Recommended — 1M TPM free tier on paid account |
| Groq | 30 | 1,000 | 6,000 | Org-level TPM shared across all models |
| NVIDIA NIM | 40 | 9,999 | 100,000 | |
| Cerebras | 30 | 9,999 | 60,000 | 1M tokens/day cap |
| OpenRouter | 20 | 50 | unlimited | 50 RPD limit on free models |
| GitHub Models | 10 | 50 | unlimited | Low RPD — use as last resort |
| Ollama | unlimited | unlimited | unlimited | Local only — no API key needed |

**Rate limit handling in the agent:** When a 429/503 response is received, `llm_client.py` automatically sleeps 15 seconds (for TPM/RPM limits) or applies exponential backoff (2ˢ seconds for other errors) before retrying.

---

## Project Structure

```
Assignment-6-Session_Codebase/
│
├── .env                        ← Gateway + MCP server environment variables
├── mcp_server.py               ← MCP stdio server (9 tools)
├── usage.json                  ← Tavily/DDG search quota tracker
├── sandbox/                    ← File sandbox for MCP file tools
│
├── llm_gatewayV3/              ← LLM Gateway V3 (FastAPI)
│   ├── main.py                 ← FastAPI app, routing logic, tier classifier
│   ├── providers.py            ← Provider adapters (Gemini, Groq, etc.)
│   ├── router.py               ← Rate limit tracking, provider selection
│   ├── cache.py                ← Gemini semantic response cache
│   ├── db.py                   ← SQLite usage logging
│   ├── schemas.py              ← Pydantic models for gateway API
│   ├── requirements.txt        ← Gateway dependencies
│   ├── static/
│   │   ├── dashboard.html      ← Live usage stats web UI
│   │   └── help.html           ← API documentation page
│   └── tests/
│       └── test_all_providers.py
│
└── Query_Codebase/             ← Cognitive agent
    ├── agent6.py               ← Main ReAct loop orchestrator
    ├── perception.py           ← Layer 1: query understanding
    ├── decision.py             ← Layer 2: next action selection
    ├── action.py               ← Layer 3: tool/memory execution
    ├── memory.py               ← Layer 4: persistent JSON memory
    ├── schemas.py              ← All Pydantic v2 inter-layer contracts
    ├── llm_client.py           ← Async HTTP client for LLM Gateway
    ├── mcp_client.py           ← Async stdio MCP client
    ├── config.py               ← Centralised configuration from env
    ├── queries.py              ← Five benchmark query definitions
    ├── run_query.py            ← CLI entrypoint
    ├── logger_setup.py         ← Rich structured logging
    ├── pop_validator.py        ← Prompt-of-Prompts quality evaluator
    ├── pyproject.toml          ← uv project config + dependencies
    ├── .env                    ← Agent environment variables
    ├── state/
    │   ├── memory.json         ← Persistent memory store
    │   └── sessions/           ← Per-run audit logs (JSON)
    └── logs/                   ← Per-run log files
```

---

## Design Principles

- **No third-party agentic frameworks** — no LangChain, AutoGen, CrewAI, or similar
- **Pydantic v2 on every boundary** — no raw dict passing between layers, no regex parsing of LLM output
- **Single LLM substrate** — all LLM calls go through LLM Gateway V3; no direct provider SDK usage
- **Perception caching** — Perception runs once per query (iteration 0), then the output is reused with updated `completed_subgoals`, saving significant token quota
- **Rate limit resilience** — automatic 15s sleep on TPM/RPM errors, exponential backoff on other failures, provider failover at the gateway level
- **Full auditability** — every iteration's inputs and outputs are saved to `state/sessions/`; every LLM call is logged to `gateway_v3.db`
- **Sandboxed file access** — all file tool operations are restricted to `./sandbox/` via path traversal check
- **Cross-session memory** — `state/memory.json` persists across process executions, enabling Query C1 → C2 cross-session recall
