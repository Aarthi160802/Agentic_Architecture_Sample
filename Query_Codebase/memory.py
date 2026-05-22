"""
memory.py — Durable persistent memory for the Agent 6 cognitive loop.

Memory is stored as a JSON file at state/memory.json and survives across
agent runs. This is the only mechanism through which information persists
between separate invocations of the agent.

Query C demonstrates this: Run 1 writes a fact, Run 2 reads it back
from the same file — even though they are separate process executions.

Architecture:
  MemoryManager.write(key, value)  →  persisted to disk immediately
  MemoryManager.read(key)          →  loaded from disk (freshest version)
  MemoryManager.snapshot()         →  dict[key → value] for LLM context
  MemoryManager.all_entries()      →  full MemoryEntry objects with metadata
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from schemas import MemoryEntry, MemoryState

logger = logging.getLogger("memory")


def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


class MemoryManager:
    """
    Thread-safe, file-backed key-value store with metadata tracking.

    Every write is immediately flushed to disk. Every read loads from disk
    to ensure cross-process consistency (Query C Run 1 → Run 2).

    Usage:
        mem = MemoryManager(state_dir=Path("state"))
        mem.write("my_key", {"fact": "value"}, tags=["important"])
        value = mem.read("my_key")
        snap = mem.snapshot()   # pass to LLM as context
    """

    def __init__(self, state_dir: Path | str = "state"):
        self._path: Path = Path(state_dir) / "memory.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock: threading.Lock = threading.Lock()
        self._ensure_file()

    # ─── Private helpers ──────────────────────────────────────────────────────

    def _ensure_file(self) -> None:
        """Create an empty MemoryState file if one doesn't exist."""
        if not self._path.exists():
            state = MemoryState(
                entries={},
                last_updated=_now_iso(),
                session_count=0,
                total_queries=0,
                created_at=_now_iso(),
            )
            self._path.write_text(
                state.model_dump_json(indent=2), encoding="utf-8"
            )
            logger.debug(f"Created new memory file: {self._path}")

    def _load(self) -> MemoryState:
        """Load the MemoryState from disk, returning a fresh object."""
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            return MemoryState.model_validate(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning(
                f"Memory file corrupted ({exc}); resetting to empty state."
            )
            state = MemoryState(
                entries={},
                last_updated=_now_iso(),
                session_count=0,
                total_queries=0,
                created_at=_now_iso(),
            )
            return state

    def _save(self, state: MemoryState) -> None:
        """Persist the MemoryState to disk atomically (write + rename)."""
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(self._path)

    # ─── Public API ───────────────────────────────────────────────────────────

    def write(
        self,
        key: str,
        value: Any,
        tags: list[str] | None = None,
        source: str = "agent",
    ) -> MemoryEntry:
        """
        Write (or overwrite) a value under the given key.

        Args:
            key:    Semantic slot name (snake_case recommended).
            value:  Any JSON-serialisable Python value.
            tags:   Optional list of semantic tags for categorisation.
            source: Name of the component writing this entry.

        Returns:
            The MemoryEntry that was written.
        """
        now = _now_iso()
        with self._lock:
            state = self._load()
            existing = state.entries.get(key)
            entry = MemoryEntry(
                key=key,
                value=value,
                created_at=existing.created_at if existing else now,
                updated_at=now,
                access_count=existing.access_count if existing else 0,
                tags=tags or (existing.tags if existing else []),
                source=source,
            )
            state.entries[key] = entry
            state.last_updated = now
            self._save(state)

        logger.info(
            f"MEMORY WRITE '{key}' "
            f"[tags={tags or []}] "
            f"[value_type={type(value).__name__}]",
            extra={"layer": "MEMORY"},
        )
        return entry

    def read(self, key: str) -> Optional[Any]:
        """
        Read the value stored under the given key.

        Increments the access_count on each read.

        Returns:
            The stored value, or None if the key does not exist.
        """
        with self._lock:
            state = self._load()
            entry = state.entries.get(key)
            if entry is None:
                logger.debug(
                    f"MEMORY READ '{key}' → NOT FOUND",
                    extra={"layer": "MEMORY"},
                )
                return None
            # Update access count
            entry.access_count += 1
            entry.updated_at = _now_iso()
            state.entries[key] = entry
            state.last_updated = _now_iso()
            self._save(state)

        logger.info(
            f"MEMORY READ '{key}' → found "
            f"(access_count={entry.access_count})",
            extra={"layer": "MEMORY"},
        )
        return entry.value

    def delete(self, key: str) -> bool:
        """
        Delete the entry under the given key.

        Returns:
            True if the key existed and was deleted, False otherwise.
        """
        with self._lock:
            state = self._load()
            if key not in state.entries:
                logger.debug(
                    f"MEMORY DELETE '{key}' → key not found",
                    extra={"layer": "MEMORY"},
                )
                return False
            del state.entries[key]
            state.last_updated = _now_iso()
            self._save(state)

        logger.info(
            f"MEMORY DELETE '{key}' → removed",
            extra={"layer": "MEMORY"},
        )
        return True

    def has(self, key: str) -> bool:
        """Return True if the key exists in memory."""
        with self._lock:
            state = self._load()
        return key in state.entries

    def snapshot(self) -> dict[str, Any]:
        """
        Return a flat dict of {key: value} for all entries.

        This is the representation passed to LLM prompts so the model
        can reason about what's already stored.
        """
        with self._lock:
            state = self._load()
        return {k: e.value for k, e in state.entries.items()}

    def all_entries(self) -> dict[str, MemoryEntry]:
        """Return all MemoryEntry objects (with metadata)."""
        with self._lock:
            state = self._load()
        return dict(state.entries)

    def clear(self) -> None:
        """Delete ALL memory entries. Used between assignment attempts."""
        with self._lock:
            state = self._load()
            count = len(state.entries)
            state.entries = {}
            state.last_updated = _now_iso()
            self._save(state)
        logger.warning(
            f"MEMORY CLEARED — removed {count} entries",
            extra={"layer": "MEMORY"},
        )

    def increment_session_count(self) -> None:
        """Increment the session counter on each agent run."""
        with self._lock:
            state = self._load()
            state.session_count += 1
            state.last_updated = _now_iso()
            self._save(state)

    def increment_query_count(self) -> None:
        """Increment the total query counter."""
        with self._lock:
            state = self._load()
            state.total_queries += 1
            state.last_updated = _now_iso()
            self._save(state)

    def stats(self) -> dict:
        """Return statistics about the current memory state."""
        with self._lock:
            state = self._load()
        return {
            "num_entries": len(state.entries),
            "session_count": state.session_count,
            "total_queries": state.total_queries,
            "last_updated": state.last_updated,
            "created_at": state.created_at,
            "memory_file": str(self._path),
            "file_size_bytes": self._path.stat().st_size if self._path.exists() else 0,
            "keys": list(state.entries.keys()),
        }

    def search_by_tag(self, tag: str) -> dict[str, Any]:
        """Return all entries that have the given tag."""
        with self._lock:
            state = self._load()
        return {
            k: e.value
            for k, e in state.entries.items()
            if tag in e.tags
        }

    def to_context_string(self) -> str:
        """
        Format memory as a human-readable string for injection into LLM prompts.

        Returns an empty string if memory is empty.
        """
        with self._lock:
            state = self._load()

        if not state.entries:
            return "(memory is empty — no facts have been stored yet)"

        lines = [f"PERSISTENT MEMORY CONTENTS ({len(state.entries)} entries):"]
        lines.append("─" * 60)
        for key, entry in state.entries.items():
            val_str = json.dumps(entry.value, ensure_ascii=False, indent=2)
            if len(val_str) > 500:
                val_str = val_str[:500] + "\n... [truncated]"
            lines.append(f"Key: {key}")
            lines.append(f"Tags: {entry.tags}")
            lines.append(f"Stored: {entry.created_at}")
            lines.append(f"Value:\n{val_str}")
            lines.append("─" * 60)

        return "\n".join(lines)


# ─── Module-level default instance ───────────────────────────────────────────
# Importing modules can use this singleton. The agent orchestrator
# re-creates it with the correct state_dir from config.

def make_memory(state_dir: Path | str = "state") -> MemoryManager:
    """Factory: create a MemoryManager with the given state directory."""
    return MemoryManager(state_dir=state_dir)
