"""Tests for SessionManager in multi_agent.session."""
from __future__ import annotations

from pathlib import Path

import pytest

from multi_agent.models import ConversationMessage
from multi_agent.session import SessionManager


def _msg(role: str, content: str) -> ConversationMessage:
    return ConversationMessage(role=role, content=content)


class TestSessionManager:
    def test_empty_session_returns_empty_list(self, session_manager: SessionManager):
        result = session_manager.get_history("nonexistent-session")
        assert result == []

    def test_append_and_retrieve(self, session_manager: SessionManager):
        msgs = [_msg("user", "Hello"), _msg("assistant", "Hi!")]
        session_manager.append_history("s1", msgs)
        history = session_manager.get_history("s1")
        assert len(history) == 2
        assert history[0].content == "Hello"
        assert history[1].content == "Hi!"

    def test_history_is_trimmed_to_max(self, temp_workspace: Path):
        sm = SessionManager(temp_workspace, max_history_turns=3, persist=False)
        msgs = [_msg("user", f"msg{i}") for i in range(6)]
        sm.append_history("s1", msgs)
        history = sm.get_history("s1")
        assert len(history) == 3
        # Most recent 3 messages should be retained.
        assert history[-1].content == "msg5"

    def test_clear_session(self, session_manager: SessionManager):
        session_manager.append_history("s2", [_msg("user", "Hello")])
        session_manager.clear_session("s2")
        assert session_manager.get_history("s2") == []

    def test_clear_nonexistent_session_is_noop(self, session_manager: SessionManager):
        session_manager.clear_session("does-not-exist")  # Should not raise.

    def test_list_sessions(self, session_manager: SessionManager):
        session_manager.append_history("s1", [_msg("user", "Hi")])
        session_manager.append_history("s2", [_msg("user", "Hey")])
        sessions = session_manager.list_sessions()
        assert "s1" in sessions
        assert "s2" in sessions

    def test_persistence_roundtrip(self, temp_workspace: Path):
        """History written to disk is re-loaded in a new SessionManager instance."""
        sm1 = SessionManager(temp_workspace, persist=True)
        sm1.append_history("persist-test", [_msg("user", "saved message")])

        # Create a new SessionManager pointing to the same directory.
        sm2 = SessionManager(temp_workspace, persist=True)
        history = sm2.get_history("persist-test")
        assert len(history) == 1
        assert history[0].content == "saved message"

    def test_no_persist_does_not_create_file(self, temp_workspace: Path):
        sm = SessionManager(temp_workspace, persist=False)
        sm.append_history("no-persist", [_msg("user", "hello")])
        sessions_dir = temp_workspace / "sessions"
        json_files = list(sessions_dir.glob("*.json"))
        assert len(json_files) == 0

    def test_get_history_returns_defensive_copy(self, session_manager: SessionManager):
        session_manager.append_history("s1", [_msg("user", "Hello")])
        h1 = session_manager.get_history("s1")
        h1.append(_msg("user", "extra"))  # Mutate the returned list.
        h2 = session_manager.get_history("s1")
        assert len(h2) == 1  # Internal state must not be affected.
