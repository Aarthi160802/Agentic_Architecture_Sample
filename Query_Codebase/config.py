"""
config.py — Centralised configuration for the Query_Codebase agent.

All settings can be overridden via environment variables or a .env file.
Import this module first in any component that needs configuration.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ─── Locate and load .env ────────────────────────────────────────────────────
_HERE = Path(__file__).parent.resolve()
load_dotenv(_HERE / ".env", override=False)   # won't clobber already-set env vars

# ─── Directory paths ─────────────────────────────────────────────────────────
BASE_DIR: Path = _HERE
STATE_DIR: Path = _HERE / os.getenv("STATE_DIR", "state")
LOGS_DIR: Path = _HERE / os.getenv("LOGS_DIR", "logs")
SANDBOX_DIR: Path = _HERE.parent / "sandbox"   # MCP server sandbox (parent project)

# Create directories if they don't exist at import time
STATE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ─── MCP Server ──────────────────────────────────────────────────────────────
# The MCP server lives one level up (in the parent Assignment directory).
# Can be overridden with an absolute path via MCP_SERVER_PATH env var.
# Always resolved to an absolute path so subprocess launch is unambiguous.
_raw_mcp = os.getenv("MCP_SERVER_PATH", str(_HERE.parent / "mcp_server.py"))
MCP_SERVER_PATH: str = str(
    (_HERE / _raw_mcp).resolve() if not os.path.isabs(_raw_mcp) else Path(_raw_mcp).resolve()
)
MCP_PYTHON: str = os.getenv("MCP_PYTHON", sys.executable)   # same interpreter

# ─── LLM Gateway V3 ──────────────────────────────────────────────────────────
GATEWAY_URL: str = os.getenv("LLM_GATEWAY_URL", "http://localhost:8101")
GATEWAY_TIMEOUT: float = float(os.getenv("GATEWAY_TIMEOUT", "120"))

# ─── Provider Preferences ────────────────────────────────────────────────────
# Default provider for all LLM calls (can be overridden per layer).
DEFAULT_PROVIDER: str = os.getenv("DEFAULT_PROVIDER", "openrouter")
PERCEPTION_PROVIDER: str = os.getenv("PERCEPTION_PROVIDER", DEFAULT_PROVIDER)
DECISION_PROVIDER: str = os.getenv("DECISION_PROVIDER", DEFAULT_PROVIDER)

# ─── Agent Behaviour ─────────────────────────────────────────────────────────
MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "12"))
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.1"))
MAX_TOKENS_PERCEPTION: int = int(os.getenv("MAX_TOKENS_PERCEPTION", "1024"))
MAX_TOKENS_DECISION: int = int(os.getenv("MAX_TOKENS_DECISION", "2048"))

# ─── Memory ──────────────────────────────────────────────────────────────────
MEMORY_FILE: Path = STATE_DIR / "memory.json"
SESSIONS_DIR: Path = STATE_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "DEBUG")
LOG_TO_FILE: bool = os.getenv("LOG_TO_FILE", "true").lower() in ("1", "true", "yes")

# ─── Tavily (for MCP server web_search) ──────────────────────────────────────
TAVILY_API_KEY: str | None = os.getenv("TAVILY_API_KEY")


def summary() -> dict:
    """Return a summary of active configuration (safe to log)."""
    return {
        "base_dir": str(BASE_DIR),
        "state_dir": str(STATE_DIR),
        "logs_dir": str(LOGS_DIR),
        "mcp_server_path": MCP_SERVER_PATH,
        "gateway_url": GATEWAY_URL,
        "default_provider": DEFAULT_PROVIDER,
        "perception_provider": PERCEPTION_PROVIDER,
        "decision_provider": DECISION_PROVIDER,
        "max_iterations": MAX_ITERATIONS,
        "temperature": TEMPERATURE,
        "log_level": LOG_LEVEL,
        "tavily_configured": bool(TAVILY_API_KEY),
    }
