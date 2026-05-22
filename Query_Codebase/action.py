"""
action.py — The Action cognitive layer.

Responsibility:
  Execute the decision produced by the Decision module.
  This is the only layer that has side effects:
    • MCP tool calls (web_search, get_time, currency_convert, etc.)
    • Memory operations (read, write, delete via MemoryManager)

  The Action layer:
    1. Receives a typed DecisionOutput
    2. Executes the specified action (tool call or memory op)
    3. Returns a typed ActionOutput with the result and an observation string

  The observation string is crafted to be maximally informative for the
  Decision module in the next iteration — it summarises exactly what happened
  and what was found, in human-readable form.

  No LLM calls are made in this module.
  All tool calls go through the MCPClient (stdio transport to mcp_server.py.py).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from memory import MemoryManager
from mcp_client import MCPClient
from schemas import ActionInput, ActionOutput, DecisionOutput

logger = logging.getLogger("action")


async def run_action(
    inp: ActionInput,
    mcp: MCPClient,
    mem: MemoryManager,
) -> ActionOutput:
    """
    Execute the action specified in inp.decision.

    Routes to:
      • _execute_tool_call() for action_type == "tool_call"
      • _execute_memory_op() for action_type == "memory_op"
      • _handle_final_answer() for action_type == "final_answer"
        (no-op — the agent loop handles this)

    Args:
        inp:  ActionInput with the decision to execute.
        mcp:  Live MCPClient session.
        mem:  MemoryManager for persistent state.

    Returns:
        Validated ActionOutput with result, observation, and timing.
    """
    decision = inp.decision
    t0 = time.perf_counter()

    logger.info(
        f"→ Action [iter={inp.iteration}] type={decision.action_type}",
        extra={"layer": "ACTION"},
    )

    try:
        if decision.action_type == "tool_call":
            output = await _execute_tool_call(decision, mcp, inp.iteration)

        elif decision.action_type == "memory_op":
            output = _execute_memory_op(decision, mem, inp.iteration)

        elif decision.action_type == "final_answer":
            # The agent loop handles final_answer — action layer just acknowledges
            output = ActionOutput(
                success=True,
                tool_used=None,
                result=None,
                observation="final_answer: agent loop will return this answer.",
                execution_time_ms=0,
            )

        else:
            output = ActionOutput(
                success=False,
                error=f"Unknown action_type: {decision.action_type}",
                observation=f"ERROR: Unknown action_type '{decision.action_type}'",
                execution_time_ms=0,
            )

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.error(
            f"Action failed [{elapsed_ms}ms]: {exc}",
            extra={"layer": "ACTION"},
        )
        output = ActionOutput(
            success=False,
            error=str(exc),
            observation=f"ERROR during {decision.action_type}: {str(exc)[:300]}",
            execution_time_ms=elapsed_ms,
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    # Update timing if not already set by sub-function
    if output.execution_time_ms == 0 and elapsed_ms > 0:
        output = output.model_copy(update={"execution_time_ms": elapsed_ms})

    status_icon = "✓" if output.success else "✗"
    logger.info(
        f"{status_icon} Action done [{output.execution_time_ms}ms] "
        f"tool={output.tool_used or 'none'} "
        f"success={output.success}",
        extra={"layer": "ACTION"},
    )
    if output.observation:
        obs_preview = output.observation
        if len(obs_preview) > 300:
            obs_preview = obs_preview[:300] + "…"
        logger.debug(
            f"  observation: {obs_preview}",
            extra={"layer": "ACTION"},
        )

    return output


# ═══════════════════════════════════════════════════════════════════════════════
# TOOL CALL EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

async def _execute_tool_call(
    decision: DecisionOutput,
    mcp: MCPClient,
    iteration: int,
) -> ActionOutput:
    """
    Invoke the specified MCP tool and wrap the result in an ActionOutput.

    Observation strings are carefully crafted per-tool to give the Decision
    module maximum useful context for the next iteration.
    """
    tc = decision.tool_call
    if tc is None:
        return ActionOutput(
            success=False,
            error="DecisionOutput has action_type='tool_call' but tool_call is None",
            observation="ERROR: tool_call field missing from decision",
        )

    tool_name = tc.tool_name
    arguments = tc.arguments

    logger.info(
        f"MCP → {tool_name}({_fmt_args(arguments)})",
        extra={"layer": "ACTION"},
    )

    t0 = time.perf_counter()
    try:
        result = await mcp.call_tool(tool_name, arguments)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ActionOutput(
            success=False,
            tool_used=tool_name,
            error=str(exc),
            execution_time_ms=elapsed_ms,
            observation=f"TOOL ERROR: {tool_name} failed — {str(exc)[:300]}",
        )

    # ── Build a rich observation string based on the tool ────────────────────
    observation = _build_observation(tool_name, arguments, result)

    logger.info(
        f"MCP ← {tool_name} [{elapsed_ms}ms]",
        extra={"layer": "ACTION"},
    )

    return ActionOutput(
        success=True,
        tool_used=tool_name,
        result=result,
        execution_time_ms=elapsed_ms,
        observation=observation,
    )


def _build_observation(tool_name: str, arguments: dict, result: Any) -> str:
    """
    Build a human-readable observation string for the given tool result.

    This string is injected into the history for the Decision module to read.
    Each tool type has a tailored format that extracts the most useful info.
    """
    try:
        if tool_name == "get_time":
            tz = arguments.get("timezone", "UTC")
            if isinstance(result, dict):
                return (
                    f"get_time({tz}) returned: "
                    f"ISO={result.get('iso', '?')} | "
                    f"Human={result.get('human', '?')} | "
                    f"Offset={result.get('offset_hours', '?')}h"
                )
            return f"get_time({tz}) returned: {result}"

        elif tool_name == "currency_convert":
            amount = arguments.get("amount", "?")
            frm = arguments.get("from_currency", "?")
            to = arguments.get("to_currency", "?")
            if isinstance(result, dict):
                return (
                    f"currency_convert({amount} {frm} → {to}): "
                    f"converted={result.get('converted', '?')} {to} | "
                    f"rate={result.get('rate', '?')} | "
                    f"date={result.get('date', '?')}"
                )
            return f"currency_convert({amount} {frm}→{to}) returned: {result}"

        elif tool_name == "web_search":
            query = arguments.get("query", "?")
            if isinstance(result, list):
                headlines = []
                for i, r in enumerate(result[:5], 1):
                    title = r.get("title", "No title")
                    url = r.get("url", "")
                    snippet = r.get("snippet", "")[:150]
                    headlines.append(f"  [{i}] {title}\n      URL: {url}\n      {snippet}")
                return (
                    f"web_search('{query}') returned {len(result)} results:\n"
                    + "\n".join(headlines)
                )
            return f"web_search('{query}') returned: {str(result)[:500]}"

        elif tool_name == "fetch_url":
            url = arguments.get("url", "?")
            if isinstance(result, dict):
                text = result.get("text", "")
                preview = text[:600] if text else "(empty)"
                return (
                    f"fetch_url({url}) returned: "
                    f"status={result.get('status', '?')} | "
                    f"length={result.get('length_bytes', '?')} bytes\n"
                    f"Content preview:\n{preview}"
                )
            return f"fetch_url({url}) returned: {str(result)[:500]}"

        elif tool_name == "create_file":
            path = arguments.get("path", "?")
            if isinstance(result, dict):
                return (
                    f"create_file('{path}') succeeded: "
                    f"size={result.get('size_bytes', '?')} bytes | "
                    f"path={result.get('path', path)}"
                )
            return f"create_file('{path}') returned: {result}"

        elif tool_name == "update_file":
            path = arguments.get("path", "?")
            if isinstance(result, dict):
                return (
                    f"update_file('{path}') succeeded: "
                    f"size={result.get('size_bytes', '?')} bytes"
                )
            return f"update_file('{path}') returned: {result}"

        elif tool_name == "list_dir":
            path = arguments.get("path", ".")
            if isinstance(result, list):
                entries = []
                for item in result:
                    name = item.get("name", "?")
                    ftype = item.get("type", "?")
                    size = item.get("size_bytes", 0)
                    entries.append(f"  {ftype:4s} {name} ({size} bytes)")
                count = len(result)
                return (
                    f"list_dir('{path}') returned {count} entries:\n"
                    + "\n".join(entries[:20])
                    + ("\n  [… more not shown]" if count > 20 else "")
                )
            return f"list_dir('{path}') returned: {result}"

        elif tool_name == "read_file":
            path = arguments.get("path", "?")
            if isinstance(result, dict):
                content = result.get("content", "")
                preview = content[:400] if content else "(empty)"
                return (
                    f"read_file('{path}') succeeded: "
                    f"size={result.get('size_bytes', '?')} bytes\n"
                    f"Content:\n{preview}"
                )
            return f"read_file('{path}') returned: {str(result)[:400]}"

        elif tool_name == "edit_file":
            path = arguments.get("path", "?")
            if isinstance(result, dict):
                return (
                    f"edit_file('{path}') succeeded: "
                    f"{result.get('replacements', '?')} replacement(s)"
                )
            return f"edit_file('{path}') returned: {result}"

        else:
            # Generic fallback
            result_str = json.dumps(result, default=str, ensure_ascii=False)
            if len(result_str) > 600:
                result_str = result_str[:600] + "…"
            return f"{tool_name}({_fmt_args(arguments)}) returned: {result_str}"

    except Exception as exc:
        return f"{tool_name}() observation error: {exc} | raw result: {str(result)[:200]}"


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY OPERATION EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════

def _execute_memory_op(
    decision: DecisionOutput,
    mem: MemoryManager,
    iteration: int,
) -> ActionOutput:
    """
    Execute a memory read, write, or delete operation.

    Returns an ActionOutput with the result and a descriptive observation.
    """
    mo = decision.memory_op
    if mo is None:
        return ActionOutput(
            success=False,
            error="DecisionOutput has action_type='memory_op' but memory_op is None",
            observation="ERROR: memory_op field missing from decision",
        )

    t0 = time.perf_counter()

    try:
        if mo.operation == "write":
            entry = mem.write(
                key=mo.key,
                value=mo.value,
                tags=mo.tags,
                source="decision",
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            val_preview = json.dumps(mo.value, ensure_ascii=False)
            if len(val_preview) > 200:
                val_preview = val_preview[:200] + "…"
            return ActionOutput(
                success=True,
                tool_used="memory:write",
                result={"key": mo.key, "written": True, "tags": mo.tags},
                execution_time_ms=elapsed_ms,
                observation=(
                    f"MEMORY WRITE succeeded: key='{mo.key}' "
                    f"tags={mo.tags} | value={val_preview}"
                ),
            )

        elif mo.operation == "read":
            value = mem.read(mo.key)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if value is None:
                return ActionOutput(
                    success=True,
                    tool_used="memory:read",
                    result=None,
                    execution_time_ms=elapsed_ms,
                    observation=(
                        f"MEMORY READ: key='{mo.key}' → NOT FOUND "
                        "(this key has not been stored yet)"
                    ),
                )
            val_preview = json.dumps(value, ensure_ascii=False)
            if len(val_preview) > 500:
                val_preview = val_preview[:500] + "…"
            return ActionOutput(
                success=True,
                tool_used="memory:read",
                result=value,
                execution_time_ms=elapsed_ms,
                observation=(
                    f"MEMORY READ: key='{mo.key}' → found. Value: {val_preview}"
                ),
            )

        elif mo.operation == "delete":
            existed = mem.delete(mo.key)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return ActionOutput(
                success=True,
                tool_used="memory:delete",
                result={"key": mo.key, "deleted": existed},
                execution_time_ms=elapsed_ms,
                observation=(
                    f"MEMORY DELETE: key='{mo.key}' → "
                    f"{'deleted' if existed else 'key not found'}"
                ),
            )

        else:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return ActionOutput(
                success=False,
                error=f"Unknown memory operation: {mo.operation}",
                execution_time_ms=elapsed_ms,
                observation=f"ERROR: Unknown memory operation '{mo.operation}'",
            )

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.error(
            f"Memory op '{mo.operation}' key='{mo.key}' failed: {exc}",
            extra={"layer": "ACTION"},
        )
        return ActionOutput(
            success=False,
            error=str(exc),
            execution_time_ms=elapsed_ms,
            observation=(
                f"ERROR: memory {mo.operation} key='{mo.key}' failed: {str(exc)[:200]}"
            ),
        )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _fmt_args(args: dict) -> str:
    """Compact argument representation for logging."""
    try:
        s = json.dumps(args, ensure_ascii=False)
    except Exception:
        s = str(args)
    return s if len(s) <= 150 else s[:150] + "…"
