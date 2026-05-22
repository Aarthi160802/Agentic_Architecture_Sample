"""
agent6.py — Main cognitive loop orchestrator for EAG V3 Session 6.

Wires the four cognitive modules together in a ReAct-style loop:

    ┌──────────────────────────────────────────────────────────┐
    │  For each iteration (up to max_iterations):              │
    │    1. PERCEPTION  — understand query + history + memory  │
    │    2. DECISION    — choose next action                   │
    │    3. ACTION      — execute tool / memory op             │
    │    4. If is_complete → break                             │
    └──────────────────────────────────────────────────────────┘

Contracts:
  • All layer inputs/outputs are Pydantic v2 models (see schemas.py)
  • All LLM calls go through LLMClient → LLM Gateway V3 (port 8101)
  • All tool calls go through MCPClient → mcp_server.py.py (stdio)
  • Memory persists to state/memory.json across runs
  • Full session audit is saved to state/sessions/<session_id>.json

Usage:
    uv run python run_query.py A
    uv run python agent6.py --query A
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from action import run_action
from decision import run_decision
from llm_client import LLMClient, make_llm_client
from logger_setup import (
    log_banner,
    log_final_answer,
    log_iteration_start,
    log_section,
    setup_logging,
)
from mcp_client import MCPClient
from memory import MemoryManager, make_memory
from perception import run_perception
from queries import QUERIES, get_query
from schemas import (
    ActionInput,
    AgentConfig,
    AgentSession,
    DecisionInput,
    IterationRecord,
    PerceptionInput,
)

logger = logging.getLogger("agent")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ═══════════════════════════════════════════════════════════════════════════════
# CORE AGENT LOOP
# ═══════════════════════════════════════════════════════════════════════════════


async def run_agent(
    query: str,
    query_label: str = "",
    cfg: AgentConfig | None = None,
) -> AgentSession:
    """
    Run the full cognitive loop for a single query.

    Args:
        query:       The natural-language query to answer.
        query_label: Human-readable label (e.g. "Query A").
        cfg:         AgentConfig; defaults to config.py values if None.

    Returns:
        A fully-populated AgentSession with all iteration records,
        the final answer, and the terminal status.
    """
    if cfg is None:
        cfg = AgentConfig(
            max_iterations=config.MAX_ITERATIONS,
            gateway_url=config.GATEWAY_URL,
            mcp_server_path=config.MCP_SERVER_PATH,
            state_dir=config.STATE_DIR,
            logs_dir=config.LOGS_DIR,
            temperature=config.TEMPERATURE,
            perception_provider=config.PERCEPTION_PROVIDER,
            decision_provider=config.DECISION_PROVIDER,
            max_tokens_perception=config.MAX_TOKENS_PERCEPTION,
            max_tokens_decision=config.MAX_TOKENS_DECISION,
        )

    # ── Session initialisation ────────────────────────────────────────────────
    session = AgentSession(
        query_label=query_label,
        query=query,
        config=cfg,
        started_at=_now_iso(),
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    log_banner(
        logger,
        f"EAG V3 Session 6 Agent  |  {query_label or 'Query'}  |  "
        f"Session {session.session_id[:8]}",
    )
    logger.info(
        f"Query: {query}",
        extra={"layer": "AGENT"},
    )
    logger.info(
        f"Config: provider={cfg.perception_provider} | "
        f"max_iter={cfg.max_iterations} | "
        f"gateway={cfg.gateway_url}",
        extra={"layer": "AGENT"},
    )

    # ── Infrastructure ────────────────────────────────────────────────────────
    mem = make_memory(state_dir=cfg.state_dir)
    mem.increment_session_count()
    mem.increment_query_count()

    llm = make_llm_client(
        gateway_url=cfg.gateway_url,
        provider=cfg.perception_provider,
        temperature=cfg.temperature,
    )

    # ── Gateway health check ──────────────────────────────────────────────────
    log_section(logger, "Gateway health check")
    gateway_ok = await llm.health_check()
    if not gateway_ok:
        logger.error(
            f"LLM Gateway V3 is not reachable at {cfg.gateway_url}. "
            "Start it with:  cd llm_gatewayV3 && python main.py",
            extra={"layer": "AGENT"},
        )
        session.status = "failed"
        session.completed_at = _now_iso()
        return session

    logger.info(
        f"✓ Gateway reachable at {cfg.gateway_url}",
        extra={"layer": "AGENT"},
    )

    # ── Memory snapshot ───────────────────────────────────────────────────────
    mem_snapshot = mem.snapshot()
    if mem_snapshot:
        log_section(logger, f"Memory snapshot ({len(mem_snapshot)} entries)")
        for k, v in mem_snapshot.items():
            v_preview = str(v)[:100]
            logger.info(
                f"  [{k}]: {v_preview}",
                extra={"layer": "AGENT"},
            )
    else:
        logger.info(
            "Memory is empty (first run or cleared state)",
            extra={"layer": "AGENT"},
        )

    # ── MCP session + main loop ───────────────────────────────────────────────
    t_total = time.perf_counter()
    history: list[dict[str, Any]] = []

    async with MCPClient(
        server_path=cfg.mcp_server_path,
        python_exec=config.MCP_PYTHON,
    ) as mcp:
        available_tools = await mcp.tool_names()
        logger.info(
            f"✓ MCP server ready: {len(available_tools)} tools available",
            extra={"layer": "AGENT"},
        )

        # ════════════════════════════════════════════════════════════════════
        #  MAIN COGNITIVE LOOP
        # ════════════════════════════════════════════════════════════════════
        cached_perception = None  # reuse after first successful call

        for iteration in range(cfg.max_iterations):
            log_iteration_start(logger, iteration, cfg.max_iterations)
            t_iter = time.perf_counter()

            iter_record = IterationRecord(
                iteration=iteration,
                timestamp=_now_iso(),
            )
            llm_calls_this_iter = 0

            # ── Refresh memory snapshot (may have changed in prior iter) ──
            mem_snapshot = mem.snapshot()

            # ── PERCEPTION ────────────────────────────────────────────────
            log_section(logger, "PERCEPTION")

            if cached_perception is None:
                # First iteration: call LLM for full perception
                perception_input = PerceptionInput(
                    query=query,
                    iteration=iteration,
                    history=history,
                    memory_snapshot=mem_snapshot,
                )
                try:
                    perception_output = await run_perception(
                        inp=perception_input,
                        llm=llm,
                        provider=cfg.perception_provider,
                    )
                    llm_calls_this_iter += 1
                    cached_perception = perception_output
                    iter_record.perception = perception_output
                except Exception as exc:
                    logger.error(
                        f"Perception failed at iteration {iteration}: {exc}",
                        extra={"layer": "AGENT"},
                    )
                    session.status = "failed"
                    break
            else:
                # Subsequent iterations: reuse cached perception, update completed_subgoals
                n_done = sum(
                    1 for h in history
                    if h.get("action", {}).get("success")
                )
                completed = cached_perception.subgoals[:n_done]
                perception_output = cached_perception.model_copy(
                    update={"completed_subgoals": completed}
                )
                iter_record.perception = perception_output
                logger.info(
                    f"[PERCEPTION] ← Using cached perception "
                    f"[{n_done}/{len(cached_perception.subgoals)} subgoals done]",
                    extra={"layer": "AGENT"},
                )

            # ── DECISION ──────────────────────────────────────────────────
            log_section(logger, "DECISION")
            decision_input = DecisionInput(
                perception=perception_output,
                history=history,
                memory_snapshot=mem_snapshot,
                iteration=iteration,
                max_iterations=cfg.max_iterations,
                available_tools=available_tools,
            )

            try:
                decision_output = await run_decision(
                    inp=decision_input,
                    llm=llm,
                    provider=cfg.decision_provider,
                )
                llm_calls_this_iter += 1
                iter_record.decision = decision_output
            except Exception as exc:
                logger.error(
                    f"Decision failed at iteration {iteration}: {exc}",
                    extra={"layer": "AGENT"},
                )
                session.status = "failed"
                break

            # ── Check for completion ──────────────────────────────────────
            if decision_output.is_complete:
                final_answer = decision_output.final_answer or ""

                iter_elapsed = int((time.perf_counter() - t_iter) * 1000)
                iter_record.duration_ms = iter_elapsed
                iter_record.llm_calls_this_iter = llm_calls_this_iter
                session.iterations.append(iter_record)

                log_final_answer(logger, final_answer)

                session.final_answer = final_answer
                session.status = "complete"
                session.total_llm_calls += llm_calls_this_iter + sum(
                    r.llm_calls_this_iter for r in session.iterations[:-1]
                )
                session.total_tool_calls = sum(
                    1 for r in session.iterations
                    if r.action and r.action.tool_used and "memory" not in (r.action.tool_used or "")
                )
                break

            # ── ACTION ────────────────────────────────────────────────────
            log_section(logger, "ACTION")
            action_input = ActionInput(
                decision=decision_output,
                iteration=iteration,
            )

            action_output = await run_action(
                inp=action_input,
                mcp=mcp,
                mem=mem,
            )
            iter_record.action = action_output

            # ── Update memory snapshot if memory was written ──────────────
            if (
                decision_output.action_type == "memory_op"
                and decision_output.memory_op
                and decision_output.memory_op.operation == "write"
                and action_output.success
            ):
                mem_snapshot = mem.snapshot()
                logger.debug(
                    f"Memory updated: {len(mem_snapshot)} entries now stored",
                    extra={"layer": "AGENT"},
                )

            # ── Record history ────────────────────────────────────────────
            history_entry: dict[str, Any] = {
                "iteration": iteration,
                "perception": perception_output.model_dump(),
                "decision": decision_output.model_dump(),
                "action": action_output.model_dump(),
            }
            history.append(history_entry)

            iter_elapsed = int((time.perf_counter() - t_iter) * 1000)
            iter_record.duration_ms = iter_elapsed
            iter_record.llm_calls_this_iter = llm_calls_this_iter
            session.iterations.append(iter_record)

            logger.info(
                f"Iteration {iteration + 1} complete in {iter_elapsed}ms",
                extra={"layer": "AGENT"},
            )

        else:
            # Loop exhausted without completing
            logger.warning(
                f"Max iterations ({cfg.max_iterations}) reached without completion.",
                extra={"layer": "AGENT"},
            )
            session.status = "max_iterations"

    # ── Session finalisation ──────────────────────────────────────────────────
    total_elapsed = int((time.perf_counter() - t_total) * 1000)
    session.total_duration_ms = total_elapsed
    session.completed_at = _now_iso()

    if session.status == "running":
        session.status = "failed"

    # Re-compute totals
    session.total_llm_calls = sum(r.llm_calls_this_iter for r in session.iterations)
    session.total_tool_calls = sum(
        1 for r in session.iterations
        if r.action and r.action.tool_used
        and not (r.action.tool_used or "").startswith("memory:")
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    log_section(logger, "SESSION SUMMARY")
    logger.info(
        f"Status:        {session.status}",
        extra={"layer": "AGENT"},
    )
    logger.info(
        f"Iterations:    {len(session.iterations)} / {cfg.max_iterations}",
        extra={"layer": "AGENT"},
    )
    logger.info(
        f"LLM calls:     {session.total_llm_calls}",
        extra={"layer": "AGENT"},
    )
    logger.info(
        f"Tool calls:    {session.total_tool_calls}",
        extra={"layer": "AGENT"},
    )
    logger.info(
        f"Total time:    {total_elapsed}ms ({total_elapsed/1000:.1f}s)",
        extra={"layer": "AGENT"},
    )

    # ── Persist session to disk ───────────────────────────────────────────────
    _save_session(session, cfg)

    return session


def _save_session(session: AgentSession, cfg: AgentConfig) -> None:
    """Save the session audit record to state/sessions/<session_id>.json."""
    try:
        sessions_dir = Path(cfg.state_dir) / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        label_slug = session.query_label.replace(" ", "_").replace("—", "").strip("_")
        filename = f"{label_slug}_{session.session_id[:8]}.json"
        path = sessions_dir / filename
        path.write_text(
            session.model_dump_json(indent=2), encoding="utf-8"
        )
        logger.info(
            f"Session saved → {path}",
            extra={"layer": "AGENT"},
        )
    except Exception as exc:
        logger.warning(
            f"Could not save session to disk: {exc}",
            extra={"layer": "AGENT"},
        )


# ═══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agent6",
        description=(
            "EAG V3 Session 6 Cognitive Agent — runs one of four target queries.\n"
            "Labels: A, B, C1 (memory write), C2 (memory read), D"
        ),
    )
    parser.add_argument(
        "query_label",
        nargs="?",
        default=None,
        help="Query label: A, B, C1, C2, or D",
    )
    parser.add_argument(
        "--query",
        "-q",
        default=None,
        help="Alternative way to specify query label",
    )
    parser.add_argument(
        "--provider",
        "-p",
        default=None,
        help="Override LLM provider (e.g. gemini, groq, nvidia)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Override max iterations",
    )
    parser.add_argument(
        "--clear-memory",
        action="store_true",
        help="Clear all persistent memory before running",
    )
    parser.add_argument(
        "--list",
        "-l",
        action="store_true",
        help="List available queries and exit",
    )
    return parser.parse_args()


async def main() -> int:
    """
    CLI entry point. Returns exit code (0 = success, 1 = failure).
    """
    args = _parse_args()

    if args.list:
        from queries import list_queries
        list_queries()
        return 0

    # Determine query label
    label = args.query_label or args.query
    if label is None:
        print("Error: specify a query label (A, B, C1, C2, D) or use --list to see options.")
        print("Example: uv run python agent6.py A")
        return 1

    label = label.upper()

    # Setup logging (before anything else)
    log_file = setup_logging(
        logs_dir=config.LOGS_DIR,
        log_level=config.LOG_LEVEL,
        session_id=label,
        to_file=config.LOG_TO_FILE,
    )
    if log_file:
        print(f"Logging to: {log_file}")

    # Lookup query
    try:
        query_def = get_query(label)
    except KeyError as exc:
        logger.error(str(exc), extra={"layer": "AGENT"})
        return 1

    # Clear memory if requested
    if args.clear_memory:
        mem = make_memory(state_dir=config.STATE_DIR)
        mem.clear()
        logger.info(
            "Memory cleared as requested.",
            extra={"layer": "AGENT"},
        )

    # Override config
    cfg = AgentConfig(
        max_iterations=args.max_iter or query_def["max_iters"],
        perception_provider=args.provider or config.PERCEPTION_PROVIDER,
        decision_provider=args.provider or config.DECISION_PROVIDER,
        gateway_url=config.GATEWAY_URL,
        mcp_server_path=config.MCP_SERVER_PATH,
        state_dir=config.STATE_DIR,
        logs_dir=config.LOGS_DIR,
        temperature=config.TEMPERATURE,
    )

    logger.info(
        f"Running {query_def['label']} — {query_def['description']}",
        extra={"layer": "AGENT"},
    )

    # Dependency check for C2
    if label == "C2":
        mem = make_memory(state_dir=config.STATE_DIR)
        snap = mem.snapshot()
        if not snap:
            logger.warning(
                "Memory is empty! Query C2 requires C1 to be run first. "
                "Run:  uv run python agent6.py C1",
                extra={"layer": "AGENT"},
            )

    # Run the agent
    session = await run_agent(
        query=query_def["query"],
        query_label=query_def["label"],
        cfg=cfg,
    )

    # ── Print result summary to stdout ────────────────────────────────────────
    print("\n" + "═" * 72)
    print(f"  RESULT: {query_def['label']}")
    print("═" * 72)
    print(f"  Status:     {session.status}")
    print(f"  Iterations: {len(session.iterations)} / {cfg.max_iterations}")
    print(f"  Duration:   {session.total_duration_ms / 1000:.1f}s")
    print(f"  LLM calls:  {session.total_llm_calls}")
    print(f"  Tool calls: {session.total_tool_calls}")
    if session.final_answer:
        print("\n  FINAL ANSWER:")
        print("  " + "─" * 60)
        for line in session.final_answer.split("\n"):
            print(f"  {line}")
    print("═" * 72 + "\n")

    return 0 if session.status == "complete" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
