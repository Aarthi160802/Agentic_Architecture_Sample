"""
logger_setup.py — Rich, coloured terminal + rotating file logging for Agent 6.

Features:
  • Terminal: coloured by level, timestamped, with cognitive-layer badges
  • File:     plain-text rotating daily logs saved to logs/
  • Named loggers for each module (perception, decision, action, memory, agent)
  • Utility helpers: log_banner(), log_iteration_start(), log_final_answer()
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

# ─── ANSI colour codes (terminal-safe) ───────────────────────────────────────
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"

_RED    = "\033[91m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_BLUE   = "\033[94m"
_MAGENTA= "\033[95m"
_CYAN   = "\033[96m"
_WHITE  = "\033[97m"
_ORANGE = "\033[38;5;214m"

# Layer colours
_LAYER_COLOURS = {
    "PERCEPTION": _CYAN,
    "DECISION":   _MAGENTA,
    "ACTION":     _ORANGE,
    "MEMORY":     _YELLOW,
    "AGENT":      _GREEN,
    "MCP":        _BLUE,
    "LLM":        _BLUE,
    "POP":        _GREEN,
}


class _ColouredFormatter(logging.Formatter):
    """Terminal formatter that adds colour based on log level and layer tag."""

    LEVEL_COLOURS = {
        logging.DEBUG:    _DIM + _WHITE,
        logging.INFO:     _WHITE,
        logging.WARNING:  _YELLOW,
        logging.ERROR:    _RED,
        logging.CRITICAL: _BOLD + _RED,
    }

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        level_col = self.LEVEL_COLOURS.get(record.levelno, _WHITE)
        level_tag = f"{level_col}{record.levelname:<8}{_RESET}"

        # Extract optional layer badge from extra
        layer = getattr(record, "layer", "")
        if layer:
            layer_col = _LAYER_COLOURS.get(layer.upper(), _WHITE)
            layer_tag = f" {_BOLD}{layer_col}[{layer}]{_RESET}"
        else:
            # Infer from logger name
            name_upper = record.name.upper()
            layer_col = next(
                (v for k, v in _LAYER_COLOURS.items() if k in name_upper),
                _WHITE
            )
            layer_tag = f" {layer_col}[{record.name}]{_RESET}"

        msg = record.getMessage()

        # Highlight key tokens in the message
        for token, colour in [
            ("✓", _GREEN), ("✗", _RED), ("→", _CYAN),
            ("FINAL ANSWER", _BOLD + _GREEN),
            ("ERROR", _RED), ("FAILED", _RED),
            ("tool_call", _ORANGE), ("memory_op", _YELLOW),
        ]:
            if token in msg:
                msg = msg.replace(token, f"{colour}{token}{_RESET}")

        return f"{_DIM}{ts}{_RESET} {level_tag}{layer_tag} {msg}"


class _PlainFormatter(logging.Formatter):
    """Plain-text formatter for file output (no ANSI codes)."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        layer = getattr(record, "layer", record.name)
        return f"[{ts}] [{record.levelname:<8}] [{layer}] {record.getMessage()}"


# ─── Global initialisation guard ─────────────────────────────────────────────
_initialised: bool = False
_log_file_path: Optional[Path] = None


def setup_logging(
    logs_dir: Path | str = "logs",
    log_level: str = "DEBUG",
    session_id: str = "",
    to_file: bool = True,
) -> Path | None:
    """
    Configure root logger with coloured terminal handler and optional file handler.

    Call once from agent6.py / run_query.py before any other imports log.

    Returns:
        Path to the log file, or None if file logging is disabled.
    """
    global _initialised, _log_file_path

    if _initialised:
        return _log_file_path

    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)

    numeric_level = getattr(logging, log_level.upper(), logging.DEBUG)

    # Root logger
    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()

    # ── Terminal handler ──────────────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(numeric_level)
    ch.setFormatter(_ColouredFormatter())
    root.addHandler(ch)

    # ── File handler ──────────────────────────────────────────────────────────
    if to_file:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        suffix = f"_{session_id}" if session_id else ""
        log_filename = logs_path / f"agent_{date_str}{suffix}.log"

        fh = RotatingFileHandler(
            log_filename,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=7,
            encoding="utf-8",
        )
        fh.setLevel(numeric_level)
        fh.setFormatter(_PlainFormatter())
        root.addHandler(fh)

        _log_file_path = log_filename

    _initialised = True
    return _log_file_path


def get_logger(name: str) -> logging.Logger:
    """Get a named logger. Call after setup_logging()."""
    return logging.getLogger(name)


# ─── Pretty-printing helpers ──────────────────────────────────────────────────

def log_banner(logger: logging.Logger, text: str, char: str = "═", width: int = 72) -> None:
    """Print a prominent banner line."""
    bar = char * width
    logger.info(f"\n{_BOLD}{_CYAN}{bar}{_RESET}")
    logger.info(f"{_BOLD}{_CYAN}  {text}{_RESET}")
    logger.info(f"{_BOLD}{_CYAN}{bar}{_RESET}")


def log_section(logger: logging.Logger, text: str, char: str = "─", width: int = 60) -> None:
    """Print a section separator."""
    bar = char * width
    logger.info(f"{_DIM}{bar}{_RESET}  {_BOLD}{text}{_RESET}")


def log_iteration_start(logger: logging.Logger, iteration: int, max_iter: int) -> None:
    """Print a highly visible iteration header."""
    bar = "━" * 68
    logger.info(
        f"\n{_BOLD}{_BLUE}{bar}{_RESET}\n"
        f"{_BOLD}{_BLUE}  ITERATION {iteration + 1} / {max_iter}{_RESET}\n"
        f"{_BOLD}{_BLUE}{bar}{_RESET}"
    )


def log_final_answer(logger: logging.Logger, answer: str) -> None:
    """Print the final answer with prominent formatting."""
    bar = "★" * 68
    logger.info(f"\n{_BOLD}{_GREEN}{bar}{_RESET}")
    logger.info(f"{_BOLD}{_GREEN}  ✓ FINAL ANSWER{_RESET}")
    logger.info(f"{_BOLD}{_GREEN}{bar}{_RESET}")
    for line in answer.split("\n"):
        logger.info(f"  {_WHITE}{line}{_RESET}")
    logger.info(f"{_BOLD}{_GREEN}{bar}{_RESET}\n")


def log_tool_call(
    logger: logging.Logger,
    tool_name: str,
    arguments: dict,
    result: object = None,
    duration_ms: int = 0,
    success: bool = True,
) -> None:
    """Log an MCP tool call with arguments and result summary."""
    status = f"{_GREEN}✓{_RESET}" if success else f"{_RED}✗{_RESET}"
    logger.info(
        f"{status} {_BOLD}{_ORANGE}TOOL → {tool_name}{_RESET}  "
        f"{_DIM}args={arguments}  [{duration_ms}ms]{_RESET}"
    )
    if result is not None:
        result_str = str(result)
        if len(result_str) > 300:
            result_str = result_str[:300] + "…"
        logger.debug(f"     result: {_DIM}{result_str}{_RESET}")


def log_llm_call(
    logger: logging.Logger,
    layer: str,
    provider: str,
    model: str,
    duration_ms: int,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    """Log an LLM API call with provider, model, and token usage."""
    layer_col = _LAYER_COLOURS.get(layer.upper(), _WHITE)
    logger.info(
        f"{layer_col}[{layer}]{_RESET} LLM call → "
        f"{_BOLD}{provider}/{model}{_RESET}  "
        f"{_DIM}in={input_tokens} out={output_tokens} [{duration_ms}ms]{_RESET}"
    )


def log_memory_op(
    logger: logging.Logger,
    operation: str,
    key: str,
    value: object = None,
    success: bool = True,
) -> None:
    """Log a memory operation."""
    status = f"{_GREEN}✓{_RESET}" if success else f"{_RED}✗{_RESET}"
    val_preview = ""
    if value is not None:
        val_str = str(value)
        val_preview = f" = {val_str[:80]}{'…' if len(val_str) > 80 else ''}"
    logger.info(
        f"{status} {_BOLD}{_YELLOW}MEMORY {operation.upper()} '{key}'{_RESET}"
        f"{_DIM}{val_preview}{_RESET}"
    )
