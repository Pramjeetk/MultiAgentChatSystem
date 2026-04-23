"""SessionManager — thread-safe conversation history store.

Sessions hold the rolling conversation history for each user session.
History is trimmed to ``max_history_turns`` on every append to prevent
unbounded growth.

Persistence
-----------
When ``persist=True`` (the default), sessions are flushed to JSON files in
``workspace_dir/sessions/`` after every ``append_history()`` call.  Files are
written atomically using ``os.replace()`` — the same pattern used by
``rag_system.workspace.WorkspaceManager`` — to prevent corrupt reads on
process crash.

Thread-safety
-------------
A per-session ``threading.Lock`` (stored in ``_locks``) serialises concurrent
reads and writes to the same session.  Different sessions never share a lock.

Cross-process safety
--------------------
``filelock.FileLock`` is acquired around each file write, preventing data loss
when multiple processes share the same workspace directory (e.g. in a
multi-worker deployment).  Read operations do not acquire the file lock because
they operate on the in-memory cache, which is always fresh after a write.
"""
from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from filelock import FileLock

from multi_agent.exceptions import SessionError
from multi_agent.logger import get_logger
from multi_agent.models import ConversationMessage

logger = get_logger(__name__)


class SessionManager:
    """Thread-safe, optionally persistent conversation history store.

    Args:
        workspace_dir:    Base directory.  Sessions are stored in
                          ``workspace_dir/sessions/``.
        max_history_turns: Maximum number of ``ConversationMessage`` entries
                           kept per session.  Older entries are trimmed first.
        persist:          If ``True``, flush sessions to disk after every
                          ``append_history()`` call.
    """

    def __init__(
        self,
        workspace_dir: Path | str,
        max_history_turns: int = 10,
        persist: bool = True,
    ) -> None:
        self._sessions_dir = Path(workspace_dir) / "sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._max_history = max_history_turns
        self._persist = persist

        # In-memory cache: session_id → List[ConversationMessage]
        self._cache: Dict[str, List[ConversationMessage]] = {}
        # Per-session threading locks.
        self._locks: Dict[str, threading.Lock] = defaultdict(threading.Lock)

        if persist:
            self._load_existing_sessions()
            logger.debug(
                "SessionManager initialised (dir=%s, loaded=%d, max_turns=%d).",
                self._sessions_dir,
                len(self._cache),
                self._max_history,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_history(self, session_id: str) -> List[ConversationMessage]:
        """Return the most recent conversation history for *session_id*.

        Args:
            session_id: Unique session identifier.

        Returns:
            List of ``ConversationMessage`` objects (most recent last).
            Empty list if the session has no history.
        """
        with self._lock_for(session_id):
            history = self._cache.get(session_id, [])
            return list(history)  # defensive copy

    def append_history(
        self,
        session_id: str,
        messages: List[ConversationMessage],
    ) -> None:
        """Append *messages* to the history for *session_id*.

        Trims history to ``max_history_turns`` after appending.  Persists to
        disk if ``session_persistence`` is enabled.

        Args:
            session_id: Unique session identifier.
            messages:   New messages to append (user + assistant turns).
        """
        if not messages:
            return
        with self._lock_for(session_id):
            current = self._cache.get(session_id, [])
            current.extend(messages)
            # Trim to the most recent N entries.
            if len(current) > self._max_history:
                current = current[-self._max_history:]
            self._cache[session_id] = current
            if self._persist:
                self._flush(session_id, current)

    def clear_session(self, session_id: str) -> None:
        """Delete all history for *session_id*.

        No-op if the session does not exist.

        Args:
            session_id: Unique session identifier.
        """
        with self._lock_for(session_id):
            self._cache.pop(session_id, None)
            session_file = self._session_path(session_id)
            if session_file.exists():
                try:
                    session_file.unlink()
                except OSError as exc:
                    logger.warning("Could not delete session file %s: %s", session_file, exc)
        logger.debug("Session '%s' cleared.", session_id)

    def list_sessions(self) -> List[str]:
        """Return all known session IDs.

        Returns:
            List of session IDs from the in-memory cache.
        """
        return list(self._cache.keys())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _lock_for(self, session_id: str) -> threading.Lock:
        """Return the threading lock for *session_id* (created on first access)."""
        return self._locks[session_id]

    def _session_path(self, session_id: str) -> Path:
        """Return the JSON file path for a session."""
        # Sanitise the session_id to be safe as a filename component.
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
        return self._sessions_dir / f"{safe_id}.json"

    def _flush(self, session_id: str, history: List[ConversationMessage]) -> None:
        """Atomically write session history to disk.

        Uses a tmp-file + ``os.replace()`` pattern for atomicity, and a
        ``FileLock`` for cross-process safety.

        Args:
            session_id: Session identifier.
            history:    Current in-memory history list to persist.
        """
        session_file = self._session_path(session_id)
        tmp_file = session_file.with_suffix(".tmp")
        lock_file = session_file.with_suffix(".lock")

        serialised = [msg.model_dump() for msg in history]

        try:
            with FileLock(str(lock_file), timeout=5):
                with tmp_file.open("w", encoding="utf-8") as fh:
                    json.dump(serialised, fh, indent=2)
                os.replace(tmp_file, session_file)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to persist session '%s': %s", session_id, exc
            )
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass

    def _load_existing_sessions(self) -> None:
        """Load all persisted session files into the in-memory cache at startup."""
        for session_file in self._sessions_dir.glob("*.json"):
            session_id = session_file.stem
            try:
                with session_file.open("r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                self._cache[session_id] = [
                    ConversationMessage.model_validate(entry) for entry in raw
                ]
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not load session file '%s': %s — skipping.",
                    session_file,
                    exc,
                )
