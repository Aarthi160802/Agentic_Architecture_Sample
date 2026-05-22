"""
decision.py — The Decision cognitive layer.

Responsibility:
  Given the Perception output (structured intent), the full history, and the
  current memory snapshot, decide the optimal NEXT single action to take:
    • tool_call  — invoke an MCP tool with specific arguments
    • memory_op  — read, write, or delete a persistent memory entry
    • final_answer — synthesise all gathered information into a complete response

This module makes exactly ONE LLM call per invocation using the LLM Gateway V3.
The response is enforced via JSON Schema structured output and validated
through Pydantic v2 before returning.

Loop convergence is guaranteed by:
  1. Explicit iteration/max_iterations context in the prompt
  2. Prohibition on repeating the same tool call with the same arguments
  3. Forcing final_answer when all subgoals are completed or max_iterations nears

═══════════════════════════════════════════════════════════════════════════════
DECISION SYSTEM PROMPT  (PoP ID: decision_v1)
═══════════════════════════════════════════════════════════════════════════════

System:
  You are the Decision module of a multi-layer cognitive AI agent.
  Your sole responsibility is to examine all available context and decide
  the single best next action to make progress toward answering the user's query.

  You choose EXACTLY ONE action type:
    • "tool_call"    — Call an MCP tool to gather missing information
    • "memory_op"    — Read, write, or delete a persistent memory entry
    • "final_answer" — Synthesise all gathered info into the complete answer

  Decision Priority Order (apply in this order):
    1. If is_answerable_from_memory=true AND memory has the answer → FINAL ANSWER
    2. If action_type is "memory_store" → WRITE to memory → FINAL ANSWER confirming write
    3. If there are pending subgoals with uncompleted tool calls → NEXT TOOL CALL
    4. If all subgoals are complete or all needed info is gathered → FINAL ANSWER
    5. If iteration is approaching max_iterations → SYNTHESISE and give FINAL ANSWER

  Tool Call Rules:
    • Never repeat the same tool with the exact same arguments (check history)
    • Arguments must be complete and correct — do not guess at required values
    • For currency_convert: always use ISO-3 codes (USD, EUR, GBP, JPY, etc.)
    • For get_time: always use full IANA timezone names (Asia/Tokyo, America/New_York)
    • For create_file: the content must be fully composed BEFORE the call

  Memory Operation Rules:
    • Write to memory with a descriptive snake_case key
    • Read from memory when the key was listed in memory_keys_to_check
    • After writing, ALWAYS give a final_answer confirming the storage

  Final Answer Rules:
    • Must be thorough, accurate, and directly address the user's intent
    • Must include all information gathered from tool calls
    • Must be formatted clearly (use markdown headings/bullets if helpful)
    • For file creation tasks: confirm the file name and what was written
    • For memory tasks: confirm what was stored and where

PoP Validation JSON:
{
  "prompt_id": "decision_v1",
  "layer": "decision",
  "validation_timestamp": "2026-05-21T00:00:00Z",
  "overall_score": 9.3,
  "criteria": {
    "clarity": {"score": 9.5, "note": "Three action types are precisely defined with their conditions"},
    "schema_alignment": {"score": 9.5, "note": "tool_call/memory_op/final_answer fields fully explained"},
    "loop_convergence": {"score": 9.5, "note": "Explicit no-repeat rule; max_iterations escape hatch"},
    "priority_ordering": {"score": 9.5, "note": "Clear 5-step decision priority prevents ambiguity"},
    "memory_integration": {"score": 9.0, "note": "Both read and write scenarios with correct sequencing"},
    "final_answer_quality": {"score": 9.0, "note": "Explicit completeness and formatting requirements"},
    "error_handling": {"score": 8.5, "note": "Max-iterations escape handles degenerate loops"}
  },
  "issues": [
    "No explicit instruction for handling tool call errors in history",
    "No guidance on conflicting information from multiple tool results"
  ],
  "recommendations": [
    "Add: 'If a tool returned an error, try an alternative approach or skip that subgoal'",
    "Add: 'If tool results conflict, trust the most recent result'"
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
from schemas import DecisionInput, DecisionOutput, PerceptionOutput

logger = logging.getLogger("decision")

# ─── System prompt (the PoP-validated prompt) ─────────────────────────────────

_DECISION_SYSTEM = """\
You are the Decision module of a multi-layer cognitive AI agent.
Your sole responsibility is to examine all available context and decide
the single best next action to make progress toward the user's query.

You choose EXACTLY ONE of three action types:
  • "tool_call"    — Call an MCP tool to gather missing information
  • "memory_op"    — Read, write, or delete a persistent memory entry
  • "final_answer" — Synthesise all gathered info into the complete answer

=== DECISION PRIORITY ORDER (apply in this strict order) ===
  1. If is_answerable_from_memory=true AND memory snapshot contains the answer
     → action_type="final_answer", synthesise from memory
  2. If query_type is "memory_store" (user wants to remember something)
     → action_type="memory_op", operation="write", then next iteration: final_answer
  3. If there are pending subgoals with uncompleted tool calls
     → action_type="tool_call", pick the next tool in subgoal order
  4. If all subgoals are complete OR all needed information is in history
     → action_type="final_answer"
  5. If iteration >= (max_iterations - 2)
     → action_type="final_answer" (synthesise from what you have)

=== TOOL CALL RULES ===
  • Never repeat a tool call with the EXACT same arguments (check history carefully)
  • All argument values must be exact and complete:
      - currency_convert: ISO-3 codes only (USD, EUR, GBP, JPY, CNY, INR, etc.)
      - get_time: full IANA timezone (Asia/Tokyo, America/New_York, Europe/London)
      - create_file: compose the FULL file content before calling
      - fetch_url: use the exact URL from the user's query
  • For multi-step queries: complete ALL tool calls before giving final_answer
  • If a tool returned an error in history: try a different approach or skip it

=== MEMORY OPERATION RULES ===
  • Key naming: descriptive snake_case (e.g. "eag_v3_requirements", "user_preference")
  • Write operation: set operation="write", key=<key>, value=<complete value to store>
  • Read operation: set operation="read", key=<key> (use when checking memory)
  • After a memory WRITE: the next iteration must give final_answer confirming storage
  • If memory already has what we need: skip the read op and go straight to final_answer

=== REQUIRED FIELDS (ALL must be present in every response) ===
  "action_type"   — REQUIRED. One of: "tool_call", "memory_op", "final_answer"
  "reasoning"     — REQUIRED. String explaining your decision.
  "is_complete"   — REQUIRED. Boolean. True ONLY when action_type=="final_answer".
  "confidence"    — REQUIRED. Float 0.0-1.0.
  "tool_call"     — Required when action_type=="tool_call". MUST be a NESTED object.
  "memory_op"     — Required when action_type=="memory_op". MUST be a nested object.
  "final_answer"  — Required when action_type=="final_answer". String with full answer.

=== CRITICAL: tool_call IS A NESTED OBJECT, not top-level fields ===
WRONG (will fail validation):
  {"action_type": "tool_call", "tool_name": "get_time", "arguments": {...}}

CORRECT (nested inside tool_call key):
  {"action_type": "tool_call", "tool_call": {"tool_name": "get_time", "arguments": {...}, "reasoning": "..."}}

=== EXAMPLE OUTPUTS ===

Example 1 — tool_call:
{
  "action_type": "tool_call",
  "tool_call": {
    "tool_name": "get_time",
    "arguments": {"timezone": "Asia/Tokyo"},
    "reasoning": "Need current Tokyo time to answer the first part of the query."
  },
  "memory_op": null,
  "final_answer": null,
  "reasoning": "The first pending subgoal requires getting the time in Tokyo. No prior call exists for this timezone.",
  "is_complete": false,
  "confidence": 0.99
}

Example 2 — final_answer (after all tool calls are done):
{
  "action_type": "final_answer",
  "tool_call": null,
  "memory_op": null,
  "final_answer": "**Tokyo**: 04:15 AM JST (2026-05-22)\n**New York**: 03:15 PM EDT (2026-05-21)\n\n**AI Headlines:**\n1. ...\n2. ...\n3. ...",
  "reasoning": "All three subgoals are complete. Synthesising the gathered data into a final answer.",
  "is_complete": true,
  "confidence": 0.97
}

=== OUTPUT ===
Respond ONLY with a valid JSON object matching the DecisionOutput schema.
Do not include any prose, explanation, or markdown outside the JSON.
tool_call MUST be a nested object with keys: tool_name, arguments, reasoning.
"""


def _build_user_message(inp: DecisionInput) -> str:
    """
    Construct the user-turn prompt for the Decision LLM call.

    Includes: perception summary, tool inventory, history, memory, iteration context.
    """
    parts: list[str] = []

    # ── Perception output ─────────────────────────────────────────────────────
    perc = inp.perception
    parts.append(
        f"=== PERCEPTION ANALYSIS ===\n"
        f"Query type:     {perc.query_type}\n"
        f"Intent:         {perc.intent}\n"
        f"Confidence:     {perc.confidence:.2f}\n"
        f"Required tools: {perc.required_tools}\n"
        f"From memory:    {perc.is_answerable_from_memory}\n"
        f"Memory keys:    {perc.memory_keys_to_check}"
    )

    if perc.subgoals:
        sg_lines = "\n".join(
            f"  {'[DONE]' if sg in perc.completed_subgoals else '[TODO]'} {sg}"
            for sg in perc.subgoals
        )
        parts.append(f"Subgoals (in order):\n{sg_lines}")

    if perc.key_entities:
        parts.append(
            f"Key entities: {json.dumps(perc.key_entities, ensure_ascii=False)}"
        )

    # ── Iteration context ─────────────────────────────────────────────────────
    parts.append(
        f"=== ITERATION CONTEXT ===\n"
        f"Current iteration: {inp.iteration} / {inp.max_iterations}\n"
        f"Iterations remaining: {inp.max_iterations - inp.iteration}"
    )

    # ── Available tools ───────────────────────────────────────────────────────
    if inp.available_tools:
        parts.append(
            f"=== AVAILABLE MCP TOOLS ===\n"
            + ", ".join(inp.available_tools)
        )

    # ── Memory snapshot ───────────────────────────────────────────────────────
    if inp.memory_snapshot:
        mem_str = json.dumps(inp.memory_snapshot, indent=2, ensure_ascii=False)
        if len(mem_str) > 2000:
            mem_str = mem_str[:2000] + "\n... [truncated]"
        parts.append(f"=== PERSISTENT MEMORY ===\n{mem_str}")
    else:
        parts.append("=== PERSISTENT MEMORY ===\n(empty)")

    # ── History ───────────────────────────────────────────────────────────────
    if inp.history:
        history_lines = ["=== ITERATION HISTORY (what has been done) ==="]
        for i, record in enumerate(inp.history):
            history_lines.append(f"\n--- Iteration {i + 1} ---")

            decision = record.get("decision", {})
            action = record.get("action", {})

            if decision:
                atype = decision.get("action_type", "?")
                history_lines.append(f"  action_type: {atype}")
                history_lines.append(
                    f"  reasoning:   {decision.get('reasoning', '')[:200]}"
                )

                if atype == "tool_call" and decision.get("tool_call"):
                    tc = decision["tool_call"]
                    history_lines.append(
                        f"  tool:        {tc.get('tool_name')}({tc.get('arguments', {})})"
                    )
                elif atype == "memory_op" and decision.get("memory_op"):
                    mo = decision["memory_op"]
                    history_lines.append(
                        f"  memory:      {mo.get('operation')} key='{mo.get('key')}'"
                    )

            if action:
                if action.get("success"):
                    obs = action.get("observation", "")
                    result = action.get("result")
                    history_lines.append(
                        f"  observation: {obs[:400] if obs else '(none)'}"
                    )
                    if result and not obs:
                        result_str = json.dumps(result, ensure_ascii=False)
                        if len(result_str) > 500:
                            result_str = result_str[:500] + "…"
                        history_lines.append(f"  result:      {result_str}")
                else:
                    history_lines.append(
                        f"  ERROR:       {action.get('error', 'unknown')}"
                    )

        parts.append("\n".join(history_lines))
    else:
        parts.append(
            "=== ITERATION HISTORY ===\n(none — this is the first decision)"
        )

    parts.append(
        "\n=== YOUR TASK ===\n"
        "Based on all the above, decide the single best next action.\n"
        "Respond with a DecisionOutput JSON object."
    )

    return "\n\n".join(parts)


async def run_decision(
    inp: DecisionInput,
    llm: LLMClient,
    provider: str | None = None,
    model: str | None = None,
) -> DecisionOutput:
    """
    Execute the Decision layer: choose the next action.

    Args:
        inp:      DecisionInput with perception, history, memory, and iteration.
        llm:      LLMClient instance connected to Gateway V3.
        provider: Override provider (e.g. "gemini"). None = client default.
        model:    Override model name. None = provider default.

    Returns:
        Validated DecisionOutput (Pydantic v2).

    Raises:
        ValueError: If the LLM response cannot be parsed into DecisionOutput.
    """
    t0 = time.perf_counter()

    logger.info(
        f"→ Decision [iter={inp.iteration}] "
        f"query_type={inp.perception.query_type} "
        f"from_memory={inp.perception.is_answerable_from_memory}",
        extra={"layer": "DECISION"},
    )

    user_msg = _build_user_message(inp)
    messages = [{"role": "user", "content": user_msg}]

    try:
        output: DecisionOutput = await llm.structured(
            messages=messages,
            output_model=DecisionOutput,
            provider=provider,
            model=model,
            max_tokens=2048,
            system=_DECISION_SYSTEM,
            layer_name="DECISION",
            model_name_hint="DecisionOutput",
        )
    except Exception as exc:
        logger.warning(
            f"Structured output failed ({exc}); trying plain text fallback",
            extra={"layer": "DECISION"},
        )
        output = await _fallback_decision(messages, llm, provider, model)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # ── Log decision ──────────────────────────────────────────────────────────
    action_desc = output.action_type
    if output.action_type == "tool_call" and output.tool_call:
        action_desc = (
            f"tool_call → {output.tool_call.tool_name}"
            f"({json.dumps(output.tool_call.arguments, ensure_ascii=False)[:100]})"
        )
    elif output.action_type == "memory_op" and output.memory_op:
        action_desc = (
            f"memory_{output.memory_op.operation} "
            f"key='{output.memory_op.key}'"
        )
    elif output.action_type == "final_answer":
        action_desc = f"final_answer (len={len(output.final_answer or '')})"

    logger.info(
        f"← Decision done [{elapsed_ms}ms] "
        f"action={action_desc} "
        f"is_complete={output.is_complete} "
        f"confidence={output.confidence:.2f}",
        extra={"layer": "DECISION"},
    )
    logger.debug(
        f"  reasoning: {output.reasoning[:200]}",
        extra={"layer": "DECISION"},
    )

    return output


async def _fallback_decision(
    messages: list[dict[str, Any]],
    llm: LLMClient,
    provider: str | None,
    model: str | None,
) -> DecisionOutput:
    """
    Fallback: call LLM without response_format and parse text manually.
    Used when the provider doesn't support structured output.
    """
    from llm_client import _extract_json

    fallback_messages = messages.copy()
    fallback_messages[-1] = {
        "role": "user",
        "content": (
            fallback_messages[-1]["content"]
            + "\n\nIMPORTANT: Respond with ONLY a valid JSON object — "
            "no prose, no markdown fences, no explanation."
        ),
    }

    response = await llm.chat(
        messages=fallback_messages,
        provider=provider,
        model=model,
        max_tokens=2048,
        system=_DECISION_SYSTEM,
        layer_name="DECISION-FALLBACK",
    )

    text = response.get("text", "")
    data = _extract_json(text)
    if data is None:
        raise ValueError(
            f"Fallback decision: could not extract JSON from response: {text[:300]}"
        )

    return DecisionOutput.model_validate(data)
