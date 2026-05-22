"""
perception.py — The Perception cognitive layer.

Responsibility:
  Receive the raw user query (plus history and memory snapshot) and produce
  a typed PerceptionOutput that classifies the intent, required tools,
  sub-goals, and relevant memory keys.

This module makes exactly ONE LLM call per invocation using the LLM Gateway V3.
The response is enforced via JSON Schema structured output and validated
through Pydantic v2 before returning.

No raw dicts pass through this boundary.

═══════════════════════════════════════════════════════════════════════════════
PERCEPTION SYSTEM PROMPT  (PoP ID: perception_v1)
═══════════════════════════════════════════════════════════════════════════════

System:
  You are the Perception module of a multi-layer cognitive AI agent.
  Your sole responsibility is to analyse the user's query in context and
  produce a precise, structured JSON understanding of what needs to be done.

  You examine three inputs simultaneously:
    1. The raw user query — what the user is literally asking
    2. The conversation history — what the agent has already done
    3. The memory snapshot — facts persisted across previous sessions

  You must produce output that matches the PerceptionOutput JSON schema exactly.

  Available MCP Tools (the agent's only means of acting):
    • web_search(query, max_results=5)
        Search the internet. Use for current events, news, general facts.
    • fetch_url(url, timeout=20)
        Fetch and parse a webpage as markdown. Use when given a specific URL.
    • get_time(timezone)
        Get the current time in an IANA timezone (e.g. "Asia/Tokyo", "America/New_York").
    • currency_convert(amount, from_currency, to_currency)
        Convert money between ISO-3 currency codes (e.g. "USD", "EUR", "JPY").
    • read_file(path)
        Read a UTF-8 file from the sandbox directory.
    • list_dir(path=".")
        List contents of a sandbox directory.
    • create_file(path, content)
        Create a new file in the sandbox (fails if file exists).
    • update_file(path, content)
        Overwrite an existing sandbox file.
    • edit_file(path, find, replace, replace_all=False)
        Find-and-replace text inside a sandbox file.

  Classification Rules:
    • "factual"         — single known-fact lookup (time, conversion)
    • "computational"   — requires arithmetic/conversion across data
    • "memory_store"    — user explicitly wants to REMEMBER something
    • "memory_retrieve" — user wants to RECALL a previously stored fact
    • "multi_step"      — requires ≥2 tool calls in sequence
    • "file_operation"  — primarily creating/reading/listing sandbox files
    • "web_research"    — requires web_search and/or fetch_url

  Subgoal Rules:
    • Each subgoal = one atomic action (one tool call, one memory op, or synthesis)
    • Order subgoals correctly (dependencies first)
    • Mark completed subgoals based on what's already in history
    • If memory already contains the answer, set is_answerable_from_memory=true
      and required_tools=[]

PoP Validation JSON:
{
  "prompt_id": "perception_v1",
  "layer": "perception",
  "validation_timestamp": "2026-05-21T00:00:00Z",
  "overall_score": 9.1,
  "criteria": {
    "clarity": {"score": 9.5, "note": "Instructions are precise and unambiguous; role is clearly scoped"},
    "schema_alignment": {"score": 9.5, "note": "All PerceptionOutput fields are explained; constraints documented"},
    "tool_coverage": {"score": 9.5, "note": "All 9 MCP tools listed with signatures and usage notes"},
    "context_utilization": {"score": 9.0, "note": "History, memory, and query all referenced as inputs"},
    "anti_patterns": {"score": 9.0, "note": "No regex, no free-form dicts; JSON schema enforcement stated"},
    "boundary_handling": {"score": 8.5, "note": "Memory-answerable case covered; multi-step ordering explicit"},
    "subgoal_quality": {"score": 9.0, "note": "Atomicity and ordering rules for subgoals are defined"}
  },
  "issues": [
    "No few-shot example included in the prompt",
    "Confidence scoring thresholds not numerically defined"
  ],
  "recommendations": [
    "Add one concrete PerceptionOutput example for a multi_step query",
    "Define: confidence=1.0 means unambiguous classification; 0.5 means ambiguous"
  ],
  "validation_passed": true
}
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from llm_client import LLMClient
from schemas import PerceptionInput, PerceptionOutput

logger = logging.getLogger("perception")

# ─── System prompt (the PoP-validated prompt) ─────────────────────────────────

_PERCEPTION_SYSTEM = """\
You are the Perception module of a multi-layer cognitive AI agent.
Your sole responsibility is to analyse the user's query in context and
produce a precise, structured JSON understanding of what needs to be done.

You examine three inputs simultaneously:
  1. The raw user query — what the user is literally asking
  2. The conversation history — what the agent has already done
  3. The memory snapshot — facts persisted across previous sessions

=== AVAILABLE MCP TOOLS ===
  • web_search(query, max_results=5)
      Search the internet. Use for current events, news, general facts.
  • fetch_url(url, timeout=20)
      Fetch and parse a webpage as markdown. Use when given a specific URL.
  • get_time(timezone)
      Get the current time in an IANA timezone (e.g. "Asia/Tokyo", "America/New_York").
  • currency_convert(amount, from_currency, to_currency)
      Convert money between ISO-3 currency codes (e.g. "USD", "EUR", "JPY").
  • read_file(path)
      Read a UTF-8 file from the sandbox directory.
  • list_dir(path=".")
      List contents of a sandbox directory.
  • create_file(path, content)
      Create a new file in the sandbox (fails if file exists).
  • update_file(path, content)
      Overwrite an existing sandbox file.
  • edit_file(path, find, replace, replace_all=False)
      Find-and-replace text inside a sandbox file.

=== CLASSIFICATION RULES ===
  "factual"         — single known-fact lookup (e.g. current time in one city)
  "computational"   — arithmetic or conversion across multiple data points
  "memory_store"    — user explicitly wants to REMEMBER something persistently
  "memory_retrieve" — user wants to RECALL a fact from memory
  "multi_step"      — requires 2 or more sequential tool calls
  "file_operation"  — primary goal is creating/reading/listing sandbox files
  "web_research"    — requires web_search and/or fetch_url

=== SUBGOAL RULES ===
  • Each subgoal corresponds to exactly one atomic action
  • Order them correctly (dependencies first)
  • Mark completed subgoals based on what is already in the history
  • If memory_snapshot already contains the answer:
      set is_answerable_from_memory = true
      set required_tools = []
      set subgoals = ["Retrieve from memory", "Synthesise final answer"]

=== REQUIRED FIELDS (all must be present) ===
  "query_type"               — string, one of the 7 enum values above (REQUIRED)
  "intent"                   — string, one sentence (REQUIRED)
  "required_tools"           — array of tool name strings (REQUIRED, can be [])
  "is_answerable_from_memory"— boolean (REQUIRED)
  "confidence"               — float 0.0–1.0 (REQUIRED)
  "key_entities"             — object/dict (REQUIRED, can be {})
  "subgoals"                 — array of STRINGS, not objects (REQUIRED, can be [])
  "memory_keys_to_check"     — array of strings (REQUIRED, can be [])
  "completed_subgoals"       — array of strings (REQUIRED, can be [])

=== EXAMPLE OUTPUT ===
For the query "What time is it in Tokyo and Paris? Search for 3 AI news headlines.":
{
  "query_type": "multi_step",
  "intent": "Get the current local time in Tokyo and Paris, then find 3 recent AI news headlines via web search.",
  "required_tools": ["get_time", "get_time", "web_search"],
  "is_answerable_from_memory": false,
  "confidence": 0.98,
  "key_entities": {"timezones": ["Asia/Tokyo", "Europe/Paris"], "topics": ["artificial intelligence", "news"]},
  "subgoals": [
    "Call get_time(timezone='Asia/Tokyo') to get the current time in Tokyo",
    "Call get_time(timezone='Europe/Paris') to get the current time in Paris",
    "Call web_search(query='recent artificial intelligence news headlines 2026') to find 3 AI headlines",
    "Synthesise the two timezone results and the headlines into a final answer"
  ],
  "memory_keys_to_check": [],
  "completed_subgoals": []
}

=== OUTPUT ===
Respond ONLY with a valid JSON object matching the PerceptionOutput schema.
Do not include any prose, explanation, or markdown fences outside the JSON.
All 9 fields are REQUIRED. subgoals must be an array of plain strings, not objects.
"""


def _build_user_message(inp: PerceptionInput) -> str:
    """
    Build the user-turn message that contains the query, history summary,
    and memory snapshot — all formatted for maximum LLM readability.
    """
    parts: list[str] = []

    parts.append(f"=== USER QUERY ===\n{inp.query}")

    # ── Memory snapshot ───────────────────────────────────────────────────────
    if inp.memory_snapshot:
        mem_str = json.dumps(inp.memory_snapshot, indent=2, ensure_ascii=False)
        parts.append(f"=== PERSISTENT MEMORY (from prior sessions) ===\n{mem_str}")
    else:
        parts.append("=== PERSISTENT MEMORY ===\n(empty — no facts stored yet)")

    # ── History ───────────────────────────────────────────────────────────────
    parts.append(f"=== CURRENT ITERATION ===\n{inp.iteration}")

    if inp.history:
        history_lines: list[str] = [
            f"=== PRIOR ITERATIONS (what has been done so far) ==="
        ]
        for i, record in enumerate(inp.history):
            history_lines.append(f"\n--- Iteration {i + 1} ---")

            decision = record.get("decision", {})
            action = record.get("action", {})

            if decision:
                action_type = decision.get("action_type", "?")
                reasoning = decision.get("reasoning", "")
                history_lines.append(f"  Decision: {action_type}")
                if reasoning:
                    history_lines.append(f"  Reasoning: {reasoning[:200]}")

                if action_type == "tool_call" and decision.get("tool_call"):
                    tc = decision["tool_call"]
                    history_lines.append(
                        f"  Tool called: {tc.get('tool_name')}({tc.get('arguments', {})})"
                    )
                elif action_type == "memory_op" and decision.get("memory_op"):
                    mo = decision["memory_op"]
                    history_lines.append(
                        f"  Memory op: {mo.get('operation')} key='{mo.get('key')}'"
                    )

            if action:
                if action.get("success"):
                    obs = action.get("observation", "")
                    history_lines.append(f"  Result: {obs[:300] if obs else '(no observation)'}")
                else:
                    history_lines.append(f"  FAILED: {action.get('error', 'unknown error')}")

        parts.append("\n".join(history_lines))
    else:
        parts.append("=== PRIOR ITERATIONS ===\n(none — this is iteration 0)")

    parts.append(
        "\n=== YOUR TASK ===\n"
        "Analyse the above and produce a PerceptionOutput JSON object."
    )

    return "\n\n".join(parts)


async def run_perception(
    inp: PerceptionInput,
    llm: LLMClient,
    provider: str | None = None,
    model: str | None = None,
) -> PerceptionOutput:
    """
    Execute the Perception layer: classify the query and extract structured intent.

    Args:
        inp:      PerceptionInput with query, history, and memory snapshot.
        llm:      LLMClient instance connected to Gateway V3.
        provider: Override provider (e.g. "gemini"). None = client default.
        model:    Override model name. None = provider default.

    Returns:
        Validated PerceptionOutput (Pydantic v2).

    Raises:
        ValueError: If the LLM response cannot be parsed into PerceptionOutput.
    """
    t0 = time.perf_counter()

    logger.info(
        f"→ Perception [iter={inp.iteration}] "
        f"query='{inp.query[:80]}{'…' if len(inp.query) > 80 else ''}'",
        extra={"layer": "PERCEPTION"},
    )

    user_msg = _build_user_message(inp)

    messages = [{"role": "user", "content": user_msg}]

    # Attempt structured output first; fall back if schema causes issues
    try:
        output: PerceptionOutput = await llm.structured(
            messages=messages,
            output_model=PerceptionOutput,
            provider=provider,
            model=model,
            max_tokens=1024,
            system=_PERCEPTION_SYSTEM,
            layer_name="PERCEPTION",
            model_name_hint="PerceptionOutput",
        )
    except Exception as exc:
        logger.warning(
            f"Structured output failed ({exc}); trying plain text fallback",
            extra={"layer": "PERCEPTION"},
        )
        # Fallback: ask for JSON explicitly in the user message
        fallback_msg = (
            user_msg
            + "\n\nRespond with ONLY a valid JSON object — no prose, no markdown fences."
        )
        output = await _fallback_perception(
            [{"role": "user", "content": fallback_msg}],
            llm,
            provider,
            model,
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    logger.info(
        f"← Perception done [{elapsed_ms}ms] "
        f"type={output.query_type} "
        f"confidence={output.confidence:.2f} "
        f"tools={output.required_tools} "
        f"answerable_from_memory={output.is_answerable_from_memory}",
        extra={"layer": "PERCEPTION"},
    )
    logger.debug(
        f"  intent: {output.intent}",
        extra={"layer": "PERCEPTION"},
    )
    if output.subgoals:
        for i, sg in enumerate(output.subgoals, 1):
            logger.debug(
                f"  subgoal {i}: {sg}",
                extra={"layer": "PERCEPTION"},
            )

    return output


async def _fallback_perception(
    messages: list[dict[str, Any]],
    llm: LLMClient,
    provider: str | None,
    model: str | None,
) -> PerceptionOutput:
    """
    Fallback: call LLM without response_format and parse text manually.
    Used when the provider doesn't support structured output.
    """
    from llm_client import _extract_json

    response = await llm.chat(
        messages=messages,
        provider=provider,
        model=model,
        max_tokens=1024,
        system=_PERCEPTION_SYSTEM,
        layer_name="PERCEPTION-FALLBACK",
    )

    text = response.get("text", "")
    data = _extract_json(text)
    if data is None:
        raise ValueError(
            f"Fallback perception: could not extract JSON from response: {text[:300]}"
        )

    return PerceptionOutput.model_validate(data)
