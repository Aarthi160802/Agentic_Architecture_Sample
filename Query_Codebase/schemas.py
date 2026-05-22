"""
schemas.py — Pydantic v2 typed contracts for every inter-layer boundary.

Architecture:
    User Query
        ↓
    PerceptionInput  →  [Perception LLM]  →  PerceptionOutput
        ↓
    DecisionInput    →  [Decision LLM]    →  DecisionOutput
        ↓
    ActionInput      →  [MCP Tool / Memory]  →  ActionOutput
        ↓
    History + Memory update
        ↓ (loop until is_complete OR max_iterations)
    Final Answer

No free-form dict passing between roles. No regex on LLM output.
Every boundary is typed, validated, and auditable.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


# ═══════════════════════════════════════════════════════════════════════════════
# PERCEPTION LAYER CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


class PerceptionInput(BaseModel):
    """
    What flows INTO the Perception module at each agent iteration.

    The Perception module receives the raw query, the full conversation history
    (all prior observations), and the current persistent memory snapshot.
    It must produce a structured understanding of user intent.
    """

    query: str = Field(description="The raw user query / task statement")
    iteration: int = Field(
        default=0, ge=0,
        description="Current agent loop iteration (0-based)"
    )
    history: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Ordered list of prior iteration records, each containing "
            "'perception', 'decision', and 'action' keys with their outputs."
        )
    )
    memory_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Key-value snapshot of the persistent memory at this moment. "
            "Values are the stored facts; keys are semantic identifiers."
        )
    )


class PerceptionOutput(BaseModel):
    """
    Typed understanding produced by the Perception module.

    This is the output of the first cognitive layer — a structured classification
    of what the user wants, what tools will be required, and what sub-goals must
    be completed in order. No raw strings pass beyond this boundary.
    """

    query_type: Literal[
        "factual",        # Single-fact lookup (e.g., current time)
        "computational",  # Math / conversion (e.g., currency)
        "memory_store",   # User wants to store a fact persistently
        "memory_retrieve", # User wants to recall a stored fact
        "multi_step",     # Multiple sequential tool calls required
        "file_operation", # Create / read / update files in sandbox
        "web_research",   # Web search + synthesis required
    ] = Field(description="Semantic classification of the user query")

    intent: str = Field(
        description=(
            "One precise sentence stating what the user wants as an end result. "
            "Must be specific and action-oriented (e.g., 'Convert 500 USD to EUR, "
            "GBP, and JPY and save the results to forex_report.txt')."
        )
    )

    required_tools: list[str] = Field(
        description=(
            "Ordered list of MCP tool names needed to fulfill the intent. "
            "Valid values: web_search, fetch_url, get_time, currency_convert, "
            "read_file, list_dir, create_file, update_file, edit_file. "
            "Empty list means the answer is already in memory."
        )
    )

    is_answerable_from_memory: bool = Field(
        description=(
            "True if and only if the memory_snapshot already contains a "
            "complete, sufficient answer — no tool calls needed."
        )
    )

    confidence: float = Field(
        ge=0.0, le=1.0,
        description=(
            "Confidence in this classification: 1.0 = certain, "
            "0.5 = moderate uncertainty, 0.0 = cannot classify."
        )
    )

    key_entities: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Named entities extracted from the query: "
            "currencies, timezones, URLs, filenames, amounts, etc. "
            "Example: {'amount': 500, 'from_currency': 'USD', 'url': 'https://...'}"
        )
    )

    subgoals: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered, atomic sub-tasks needed to fulfill the intent. "
            "Each sub-goal should correspond to exactly one tool call or "
            "one memory operation. Example: ['Call get_time(Tokyo)', "
            "'Call web_search(Japan tech news)', 'Synthesize final answer']"
        )
    )

    memory_keys_to_check: list[str] = Field(
        default_factory=list,
        description=(
            "Keys in the memory_snapshot that are directly relevant to "
            "answering this query. Used by the Decision module to quickly "
            "locate relevant stored facts."
        )
    )

    completed_subgoals: list[str] = Field(
        default_factory=list,
        description=(
            "Sub-goals from previous iterations that have already been "
            "completed, inferred from the history. Used to avoid re-doing work."
        )
    )


# ═══════════════════════════════════════════════════════════════════════════════
# DECISION LAYER CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


class ToolCallSpec(BaseModel):
    """A fully-specified MCP tool invocation."""

    tool_name: str = Field(
        description=(
            "Exact MCP tool name. One of: web_search, fetch_url, get_time, "
            "currency_convert, read_file, list_dir, create_file, update_file, edit_file."
        )
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Tool arguments as key-value pairs matching the tool's signature. "
            "Example for currency_convert: "
            "{'amount': 500, 'from_currency': 'USD', 'to_currency': 'EUR'}"
        )
    )
    reasoning: str = Field(
        description=(
            "Concise explanation of why this specific tool call is the "
            "correct next step, referencing what information is still missing."
        )
    )


class MemoryOperation(BaseModel):
    """A typed memory read, write, or delete operation."""

    operation: Literal["read", "write", "delete"] = Field(
        description="Type of memory operation"
    )
    key: str = Field(
        description=(
            "Semantic memory slot key (snake_case). "
            "Example: 'eag_v3_session6_facts', 'user_deadline', 'forex_results'"
        )
    )
    value: Optional[Any] = Field(
        default=None,
        description="Value to write (None for read/delete operations)"
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Semantic tags for categorization (e.g., ['session6', 'deadline'])"
    )
    reason: str = Field(
        default="",
        description="Why this memory operation is needed at this point"
    )


class DecisionInput(BaseModel):
    """What flows INTO the Decision module."""

    perception: PerceptionOutput = Field(
        description="Structured query understanding from the Perception module"
    )
    history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Full iteration history including all tool results so far"
    )
    memory_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="Current persistent memory contents"
    )
    iteration: int = Field(default=0, ge=0, description="Current iteration number")
    max_iterations: int = Field(default=10, ge=1, description="Maximum allowed iterations")
    available_tools: list[str] = Field(
        default_factory=list,
        description="MCP tools confirmed available from the server"
    )


class DecisionOutput(BaseModel):
    """
    The typed decision produced by the Decision module.

    Exactly one of {tool_call, memory_op, final_answer} will be populated,
    determined by action_type. The model_validator enforces this contract.
    """

    action_type: Literal["tool_call", "memory_op", "final_answer"] = Field(
        description=(
            "What kind of action to take: "
            "'tool_call' = invoke an MCP tool, "
            "'memory_op' = read/write/delete from persistent memory, "
            "'final_answer' = synthesize and return the complete answer."
        )
    )

    tool_call: Optional[ToolCallSpec] = Field(
        default=None,
        description="Populated when action_type == 'tool_call'. Null otherwise."
    )

    memory_op: Optional[MemoryOperation] = Field(
        default=None,
        description="Populated when action_type == 'memory_op'. Null otherwise."
    )

    final_answer: Optional[str] = Field(
        default=None,
        description=(
            "The complete, formatted answer to the user query. "
            "Populated only when action_type == 'final_answer'. "
            "Must be thorough, accurate, and directly address the intent."
        )
    )

    reasoning: str = Field(
        description=(
            "Step-by-step chain-of-thought reasoning explaining why this "
            "specific action is the optimal next step given the full context."
        )
    )

    is_complete: bool = Field(
        default=False,
        description=(
            "True only when action_type == 'final_answer'. "
            "Signals the agent loop to stop."
        )
    )

    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Confidence in this decision [0,1]"
    )

    @model_validator(mode="after")
    def enforce_action_type_consistency(self) -> "DecisionOutput":
        """Ensure exactly the right field is populated for each action_type."""
        if self.action_type == "tool_call" and self.tool_call is None:
            raise ValueError(
                "tool_call must be populated when action_type == 'tool_call'"
            )
        if self.action_type == "memory_op" and self.memory_op is None:
            raise ValueError(
                "memory_op must be populated when action_type == 'memory_op'"
            )
        if self.action_type == "final_answer":
            if not self.final_answer:
                raise ValueError(
                    "final_answer must be non-empty when action_type == 'final_answer'"
                )
            # Automatically set is_complete for final_answer actions
            object.__setattr__(self, "is_complete", True)
        return self


# ═══════════════════════════════════════════════════════════════════════════════
# ACTION LAYER CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


class ActionInput(BaseModel):
    """What flows INTO the Action module."""

    decision: DecisionOutput = Field(
        description="The typed decision from the Decision module"
    )
    iteration: int = Field(default=0, ge=0, description="Current iteration number")


class ActionOutput(BaseModel):
    """
    Typed result returned by the Action module after executing the decision.

    Captures what happened, what was returned, any errors, timing, and a
    human-readable observation that is injected into the history for the
    next iteration's context.
    """

    success: bool = Field(description="True if the action completed without error")
    tool_used: Optional[str] = Field(
        default=None,
        description="Name of the MCP tool that was called (if action was a tool_call)"
    )
    result: Any = Field(
        default=None,
        description=(
            "Structured result from the action: "
            "dict/list from tool call, None for memory write, "
            "the stored value for memory read."
        )
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if success=False"
    )
    execution_time_ms: int = Field(
        default=0, ge=0,
        description="Wall-clock time taken by the action in milliseconds"
    )
    observation: str = Field(
        default="",
        description=(
            "Human-readable summary of what the action did and what it found. "
            "Injected verbatim into the history for the next iteration. "
            "Example: 'get_time returned: 2026-05-21T15:30:00+09:00 (JST, Tokyo)'"
        )
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY LAYER CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


class MemoryEntry(BaseModel):
    """A single persistent memory entry, stored in state/memory.json."""

    key: str = Field(description="Semantic key (snake_case)")
    value: Any = Field(description="Stored value (any JSON-serializable type)")
    created_at: str = Field(
        description="ISO 8601 datetime string of when this entry was first created"
    )
    updated_at: str = Field(
        description="ISO 8601 datetime string of the most recent update"
    )
    access_count: int = Field(
        default=0, ge=0,
        description="Number of times this entry has been read"
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Semantic tags for categorization and retrieval"
    )
    source: str = Field(
        default="agent",
        description="Which component created this entry (perception/decision/action/agent)"
    )


class MemoryState(BaseModel):
    """
    Complete persistent memory state — serialized to state/memory.json.

    This is the durable memory that persists across agent runs.
    Query C relies on this: Run 1 writes a fact, Run 2 reads it back.
    """

    version: int = Field(default=2, description="Schema version for migration")
    entries: dict[str, MemoryEntry] = Field(
        default_factory=dict,
        description="All memory entries, keyed by semantic key"
    )
    last_updated: str = Field(
        description="ISO 8601 datetime of most recent modification"
    )
    session_count: int = Field(
        default=0, ge=0,
        description="Total number of agent sessions that have used this memory"
    )
    total_queries: int = Field(
        default=0, ge=0,
        description="Total number of queries processed across all sessions"
    )
    created_at: str = Field(
        description="ISO 8601 datetime of when this memory file was first created"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT ORCHESTRATION CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


class AgentConfig(BaseModel):
    """
    Configuration for the agent6.py orchestrator.

    All fields have sensible defaults; override via environment variables
    or by passing a custom config to run_agent().
    """

    max_iterations: int = Field(
        default=10, ge=1,
        description="Hard cap on agent loop iterations before forced stop"
    )
    llm_provider: str = Field(
        default="gemini",
        description=(
            "Default LLM provider for all layers. "
            "Overridden per-layer by perception_provider / decision_provider."
        )
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="Specific model name to use (None = provider default)"
    )
    gateway_url: str = Field(
        default="http://localhost:8101",
        description="Base URL of the LLM Gateway V3 instance"
    )
    mcp_server_path: str = Field(
        default="../mcp_server.py",
        description="Path to the MCP server Python script (relative or absolute)"
    )
    state_dir: Union[str, Path] = Field(
        default="state",
        description="Directory for persistent state files (memory.json, sessions)"
    )
    logs_dir: Union[str, Path] = Field(
        default="logs",
        description="Directory for log files"
    )

    @field_validator("state_dir", "logs_dir", mode="before")
    @classmethod
    def _coerce_path_to_str(cls, v: object) -> str:
        return str(v)
    temperature: float = Field(
        default=0.1, ge=0.0, le=2.0,
        description="LLM temperature (low = more deterministic, better for structured output)"
    )
    perception_provider: str = Field(
        default="gemini",
        description="LLM provider used for the Perception layer"
    )
    decision_provider: str = Field(
        default="gemini",
        description="LLM provider used for the Decision layer"
    )
    max_tokens_perception: int = Field(
        default=1024, ge=64,
        description="Max tokens for Perception LLM calls"
    )
    max_tokens_decision: int = Field(
        default=2048, ge=64,
        description="Max tokens for Decision LLM calls"
    )


class IterationRecord(BaseModel):
    """Full audit record of one complete agent iteration (perception→decision→action)."""

    iteration: int = Field(ge=0, description="0-based iteration index")
    perception: Optional[PerceptionOutput] = Field(
        default=None, description="Output from the Perception module"
    )
    decision: Optional[DecisionOutput] = Field(
        default=None, description="Output from the Decision module"
    )
    action: Optional[ActionOutput] = Field(
        default=None, description="Output from the Action module"
    )
    timestamp: str = Field(description="ISO 8601 datetime of when this iteration started")
    duration_ms: int = Field(
        default=0, ge=0,
        description="Total wall-clock time for this iteration in milliseconds"
    )
    llm_calls_this_iter: int = Field(
        default=0, ge=0,
        description="Number of LLM API calls made in this iteration (perception + decision)"
    )


class AgentSession(BaseModel):
    """
    Complete, auditable record of an agent session.

    Saved to state/sessions/ on completion. Used for debugging,
    analysis, and demonstration purposes.
    """

    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique session identifier (UUIDv4)"
    )
    query_label: str = Field(
        default="",
        description="Human-readable label (e.g., 'Query A', 'Query C Run 1')"
    )
    query: str = Field(description="The raw user query")
    config: AgentConfig = Field(
        default_factory=AgentConfig,
        description="Configuration used for this session"
    )
    iterations: list[IterationRecord] = Field(
        default_factory=list,
        description="Ordered list of all iteration records"
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="The final answer returned to the user"
    )
    status: Literal["running", "complete", "failed", "max_iterations"] = Field(
        default="running",
        description="Terminal status of this session"
    )
    started_at: str = Field(description="ISO 8601 datetime of session start")
    completed_at: Optional[str] = Field(
        default=None,
        description="ISO 8601 datetime of session completion"
    )
    total_duration_ms: int = Field(
        default=0, ge=0,
        description="Total wall-clock duration of the session in milliseconds"
    )
    total_llm_calls: int = Field(
        default=0, ge=0,
        description="Total LLM API calls made across all iterations"
    )
    total_tool_calls: int = Field(
        default=0, ge=0,
        description="Total MCP tool calls made across all iterations"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PoP VALIDATION CONTRACTS
# ═══════════════════════════════════════════════════════════════════════════════


class PopCriterion(BaseModel):
    """Score and note for a single PoP evaluation criterion."""

    score: float = Field(ge=0.0, le=10.0, description="Score out of 10")
    note: str = Field(description="Explanation of the score")


class PopValidationResult(BaseModel):
    """
    Prompt of Prompts (PoP) validation result.

    A meta-evaluation of the quality and effectiveness of a cognitive layer prompt.
    """

    prompt_id: str = Field(description="Identifier of the prompt being validated")
    layer: Literal["perception", "decision", "action", "memory"] = Field(
        description="Which cognitive layer this prompt belongs to"
    )
    validation_timestamp: str = Field(
        description="ISO 8601 datetime of validation"
    )
    overall_score: float = Field(
        ge=0.0, le=10.0,
        description="Weighted average score out of 10"
    )
    criteria: dict[str, PopCriterion] = Field(
        description=(
            "Individual criterion scores: clarity, schema_alignment, "
            "tool_coverage, anti_patterns, boundary_handling, etc."
        )
    )
    issues: list[str] = Field(
        default_factory=list,
        description="List of identified issues or weaknesses"
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Actionable recommendations for improvement"
    )
    validation_passed: bool = Field(
        description="True if overall_score >= 7.5 and no critical issues"
    )
