"""Tests for ProductAgent in multi_agent.product_agent."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from multi_agent.models import ConversationMessage, ProductConfig
from multi_agent.product_agent import ProductAgent, _build_default_system_prompt


class TestDefaultSystemPrompt:
    def test_contains_display_name(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet service",
            document_paths=[],
        )
        prompt = _build_default_system_prompt(config)
        assert "OlaMoney" in prompt

    def test_contains_tool_instructions(self):
        config = ProductConfig(
            product_name="phonepe",
            display_name="PhonePe",
            description="UPI service",
            document_paths=[],
        )
        prompt = _build_default_system_prompt(config)
        assert "get_document_structure" in prompt


class TestProductAgentProperties:
    def test_product_name(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet",
            document_paths=[],
        )
        agent = ProductAgent(config)
        assert agent.product_name == "olamoney"

    def test_display_name(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet",
            document_paths=[],
        )
        agent = ProductAgent(config)
        assert agent.display_name == "OlaMoney"

    def test_is_ready_false_before_initialize(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet",
            document_paths=[],
        )
        agent = ProductAgent(config)
        assert agent.is_ready is False

    def test_doc_ids_empty_before_initialize(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet",
            document_paths=[],
        )
        agent = ProductAgent(config)
        assert agent.doc_ids == []


class TestProductAgentQuery:
    def test_query_when_not_ready_returns_error_result(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet",
            document_paths=[],
        )
        agent = ProductAgent(config)
        result = agent.query("What is cashback?")

        assert result.error is not None
        assert result.product_name == "olamoney"

    def test_query_with_history_builds_context(self, tmp_path):
        """Verify that history is incorporated into the question."""
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Wallet",
            document_paths=[],
            workspace_dir=tmp_path / "olamoney",
        )
        agent = ProductAgent(config)
        # Manually mark as ready and inject a fake doc.
        agent._ready = True
        agent._doc_ids = ["fake-doc"]

        # Mock the internal _agent.run() to capture the question.
        captured_questions = []

        def fake_run(documents, doc_id, question):
            captured_questions.append(question)
            from rag_system.models import QueryResult  # noqa: PLC0415
            return QueryResult(
                answer="Test answer",
                citations=[],
                turns_used=1,
                doc_id=doc_id,
            )

        agent._agent.run = fake_run
        agent._workspace = MagicMock()
        agent._workspace.load.return_value = {"id": "fake-doc", "structure": []}
        agent._doc_cache = {}

        history = [
            ConversationMessage(role="user", content="Hello"),
            ConversationMessage(role="assistant", content="Hi there!"),
        ]
        agent.query("What is cashback?", history=history)

        assert len(captured_questions) == 1
        assert "Hello" in captured_questions[0]
        assert "What is cashback?" in captured_questions[0]


class TestBuildQuestion:
    def test_no_history_returns_plain_question(self, tmp_path):
        config = ProductConfig(
            product_name="test",
            display_name="Test",
            description="desc",
            document_paths=[],
            workspace_dir=tmp_path / "test",
        )
        agent = ProductAgent(config)
        result = agent._build_question("What is cashback?", None)
        assert result == "What is cashback?"

    def test_with_history_includes_context_header(self, tmp_path):
        config = ProductConfig(
            product_name="test",
            display_name="Test",
            description="desc",
            document_paths=[],
            workspace_dir=tmp_path / "test",
        )
        agent = ProductAgent(config)
        history = [ConversationMessage(role="user", content="Hi")]
        result = agent._build_question("What is X?", history)
        assert "Previous conversation for context" in result
        assert "What is X?" in result
