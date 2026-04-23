"""Tests for domain models in multi_agent.models."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from multi_agent.models import (
    AgentResult,
    ChatResponse,
    ConversationMessage,
    ProductConfig,
    RoutingDecision,
)


class TestProductConfig:
    def test_workspace_dir_defaults_to_product_name(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="OlaMoney wallet",
            document_paths=[],
        )
        assert config.workspace_dir == Path("./workspace/olamoney")

    def test_explicit_workspace_dir_is_preserved(self):
        custom = Path("/tmp/custom")
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="desc",
            document_paths=[],
            workspace_dir=custom,
        )
        assert config.workspace_dir == custom

    def test_system_prompt_defaults_to_empty(self):
        config = ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="desc",
            document_paths=[],
        )
        assert config.system_prompt == ""


class TestAgentResult:
    def test_succeeded_true_when_no_error(self):
        result = AgentResult(product_name="olamoney", answer="Yes.", error=None)
        assert result.succeeded is True

    def test_succeeded_false_when_error_set(self):
        result = AgentResult(product_name="olamoney", answer="Error.", error="timeout")
        assert result.succeeded is False

    def test_is_frozen(self):
        result = AgentResult(product_name="olamoney", answer="Yes.")
        with pytest.raises(ValidationError):
            result.answer = "changed"


class TestConversationMessage:
    def test_role_validation(self):
        msg = ConversationMessage(role="user", content="Hello")
        assert msg.role == "user"

    def test_invalid_role_raises(self):
        with pytest.raises(ValidationError):
            ConversationMessage(role="invalid_role", content="Hello")

    def test_timestamp_is_set_automatically(self):
        msg = ConversationMessage(role="user", content="Hello")
        assert msg.timestamp != ""
        assert "T" in msg.timestamp  # ISO-8601 format

    def test_agent_defaults_to_empty(self):
        msg = ConversationMessage(role="assistant", content="Hi!")
        assert msg.agent == ""


class TestRoutingDecision:
    def test_empty_target_agents(self):
        decision = RoutingDecision(target_agents=[], rationale="off-topic")
        assert decision.target_agents == []

    def test_single_target(self):
        decision = RoutingDecision(target_agents=["olamoney"], rationale="wallet question")
        assert len(decision.target_agents) == 1


class TestChatResponse:
    def test_answer_field(self):
        response = ChatResponse(
            answer="Test answer",
            sources_used=["olamoney"],
            session_id="s1",
        )
        assert response.answer == "Test answer"
        assert response.sources_used == ["olamoney"]

    def test_is_frozen(self):
        response = ChatResponse(
            answer="Test",
            sources_used=[],
            session_id="s1",
        )
        with pytest.raises(ValidationError):
            response.answer = "changed"
