"""
mcp_client.py — Async MCP stdio client for Agent 6.

Communicates with the MCP server (mcp_server.py) over its stdio transport
using the official `mcp` Python library. A single persistent subprocess is
created and reused across all tool calls in a session.

The client exposes:
  • list_tools()       — discover available tools from the server
  • call_tool(name, args) — invoke a tool and return its structured result
  • Used as an async context manager in agent6.py

Usage pattern (in agent6.py):
    async with MCPClient(server_path) as mcp:
        tools = await mcp.list_tools()
        result = await mcp.call_tool("get_time", {"timezone": "UTC"})
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger("mcp")


class MCPClient:
    """
    Async MCP client that wraps a stdio-transport MCP server subprocess.

    Uses the official `mcp` library's ClientSession + stdio_client.
    The subprocess is kept alive for the lifetime of the async context
    to avoid the overhead of restarting it for each tool call.
    """

    def __init__(self, server_path: str | Path, python_exec: str = sys.executable):
        self.server_path = str(server_path)
        self.python_exec = python_exec
        self._session = None
        self._cm_stack = None
        self._tools_cache: list[dict] | None = None

    async def __aenter__(self) -> "MCPClient":
        await self._start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._stop()

    async def _start(self) -> None:
        """Launch the MCP server subprocess and initialise the session."""
        from contextlib import AsyncExitStack

        # ── Pre-flight: verify the server script actually exists ──────────────
        server_path_obj = Path(self.server_path)
        if not server_path_obj.exists():
            raise FileNotFoundError(
                f"MCP server script not found: '{self.server_path}'\n"
                f"Check MCP_SERVER_PATH in your .env file.\n"
                f"Tip: run  Get-Item '../mcp_server*'  to find the actual filename."
            )

        try:
            from mcp import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client
        except ImportError as exc:
            raise ImportError(
                "The 'mcp' package is required. "
                "Install it with:  uv add mcp\n"
                f"Original error: {exc}"
            ) from exc

        server_params = StdioServerParameters(
            command=self.python_exec,
            args=[self.server_path],
            env=None,  # inherit parent environment (TAVILY_API_KEY etc.)
        )

        logger.info(
            f"Starting MCP server: {self.python_exec} {self.server_path}",
            extra={"layer": "MCP"},
        )

        self._cm_stack = AsyncExitStack()

        try:
            read_stream, write_stream = await self._cm_stack.enter_async_context(
                stdio_client(server_params)
            )
            self._session = await self._cm_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self._session.initialize()
            logger.info(
                "MCP session initialised ✓",
                extra={"layer": "MCP"},
            )
        except Exception as exc:
            await self._cm_stack.aclose()
            diag = _diagnose_server_crash(self.python_exec, self.server_path)
            raise RuntimeError(
                f"Failed to start MCP server at '{self.server_path}': {exc}\n"
                + diag
            ) from exc

    async def _stop(self) -> None:
        """Tear down the MCP session and subprocess."""
        if self._cm_stack:
            try:
                await self._cm_stack.aclose()
            except Exception as exc:
                logger.debug(f"MCP shutdown warning: {exc}", extra={"layer": "MCP"})
            self._cm_stack = None
            self._session = None
        logger.debug("MCP session closed", extra={"layer": "MCP"})

    # ─── Public API ───────────────────────────────────────────────────────────

    async def list_tools(self) -> list[dict[str, Any]]:
        """
        Discover all tools available from the MCP server.

        Returns a list of dicts with keys: name, description, inputSchema.
        Results are cached for the lifetime of the session.
        """
        if self._tools_cache is not None:
            return self._tools_cache

        if self._session is None:
            raise RuntimeError("MCPClient is not started. Use as async context manager.")

        result = await self._session.list_tools()
        tools = []
        for tool in result.tools:
            tools.append({
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": (
                    tool.inputSchema.model_dump()
                    if hasattr(tool.inputSchema, "model_dump")
                    else (tool.inputSchema or {})
                ),
            })

        self._tools_cache = tools
        names = [t["name"] for t in tools]
        logger.info(
            f"MCP tools discovered: {names}",
            extra={"layer": "MCP"},
        )
        return tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """
        Call an MCP tool and return its parsed result.

        The MCP protocol returns content as a list of typed content objects.
        This method extracts the text content and parses JSON where possible.

        Args:
            tool_name:  Name of the MCP tool to call.
            arguments:  Dict of arguments matching the tool's input schema.

        Returns:
            Parsed result: dict / list / str depending on the tool's output.

        Raises:
            RuntimeError: If the tool call fails or the server is not started.
        """
        if self._session is None:
            raise RuntimeError("MCPClient is not started. Use as async context manager.")

        t0 = time.perf_counter()
        logger.info(
            f"MCP call → {tool_name}({_safe_args_repr(arguments)})",
            extra={"layer": "MCP"},
        )

        try:
            result = await self._session.call_tool(tool_name, arguments)
        except Exception as exc:
            elapsed = int((time.perf_counter() - t0) * 1000)
            logger.error(
                f"MCP tool '{tool_name}' raised: {exc} [{elapsed}ms]",
                extra={"layer": "MCP"},
            )
            raise

        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        # ── Extract text content ──────────────────────────────────────────────
        content_items = result.content or []
        texts: list[str] = []
        for item in content_items:
            if hasattr(item, "type") and item.type == "text":
                texts.append(item.text or "")
            elif hasattr(item, "text"):
                texts.append(str(item.text or ""))
            elif isinstance(item, str):
                texts.append(item)

        raw_text = "\n".join(texts).strip()

        # ── Parse JSON ────────────────────────────────────────────────────────
        parsed = _try_parse_json(raw_text)
        outcome = parsed if parsed is not None else raw_text

        logger.info(
            f"MCP ← {tool_name} [{elapsed_ms}ms] "
            f"result_type={type(outcome).__name__}",
            extra={"layer": "MCP"},
        )
        if logger.isEnabledFor(logging.DEBUG):
            preview = str(outcome)
            if len(preview) > 400:
                preview = preview[:400] + "…"
            logger.debug(f"     raw: {preview}", extra={"layer": "MCP"})

        return outcome

    async def tool_names(self) -> list[str]:
        """Return just the names of available tools."""
        tools = await self.list_tools()
        return [t["name"] for t in tools]


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _diagnose_server_crash(python_exec: str, server_path: str) -> str:
    """
    Run the server script briefly in a subprocess and capture stderr.

    If the server crashes on import (e.g. missing module), the traceback
    appears in stderr within milliseconds. If it starts successfully it
    will block waiting for stdio — we timeout after 3 s and report "OK".
    """
    try:
        result = subprocess.run(
            [python_exec, server_path],
            capture_output=True,
            text=True,
            timeout=3,
        )
        stderr = (result.stderr or "").strip()
        if stderr:
            # Truncate long tracebacks
            if len(stderr) > 1500:
                stderr = stderr[-1500:]
            return f"\nServer stderr output:\n{stderr}"
        if result.returncode and result.returncode != 0:
            return f"\nServer exited with code {result.returncode} and no stderr."
        return ""
    except subprocess.TimeoutExpired:
        # Server is running fine — the 3 s timeout is expected normal behaviour
        return "\n(Diagnostic: server process started and ran for 3 s without crashing — MCP handshake issue)"
    except Exception as diag_exc:
        return f"\n(Diagnostic failed: {diag_exc})"


def _safe_args_repr(args: dict) -> str:
    """Compact, safe representation of tool arguments for logging."""
    try:
        s = json.dumps(args, ensure_ascii=False)
    except Exception:
        s = str(args)
    return s if len(s) <= 200 else s[:200] + "…"


def _try_parse_json(text: str) -> Any | None:
    """Try to parse text as JSON; return None if it isn't valid JSON."""
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
