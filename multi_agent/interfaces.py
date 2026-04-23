"""Structural protocols (interfaces) for MultiAgentChatSystem.

Re-exports ``LLMClientProtocol`` and ``WorkspaceBackendProtocol`` from
``rag_system.interfaces`` so the rest of this package has a single import path.

New protocols specific to this package (e.g. ``SessionBackendProtocol``) are
defined here so all DI contracts live in one place.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

# Re-export rag_system protocols unchanged — satisfying these is sufficient
# for all LLM client and workspace backend substitutions in this package.
from rag_system.interfaces import (  # noqa: F401
    LLMClientProtocol,
    WorkspaceBackendProtocol,
)


@runtime_checkable
class SessionBackendProtocol(Protocol):
    """Structural protocol for the session persistence backend.

    The default implementation is ``SessionManager`` (JSON files on disk).
    Alternative implementations (Redis, SQLite, etc.) need only satisfy this
    protocol without explicit inheritance.
    """

    def get_history(self, session_id: str) -> list:
        """Return conversation history for *session_id* (most recent N turns).

        Returns:
            List of ``ConversationMessage``-compatible dicts.
            Empty list if the session does not exist.
        """
        ...

    def append_history(self, session_id: str, messages: list) -> None:
        """Append *messages* to the history for *session_id*.

        Trims history to ``max_history_turns`` after appending.
        Persists to disk if ``session_persistence`` is enabled.

        Args:
            session_id: Session identifier.
            messages: New ``ConversationMessage`` dicts to append.
        """
        ...

    def clear_session(self, session_id: str) -> None:
        """Delete all history for *session_id*.

        No-op if the session does not exist.
        """
        ...
