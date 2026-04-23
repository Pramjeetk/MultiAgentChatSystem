"""Shared pytest fixtures for MultiAgentChatSystem tests.

All external API calls (Ollama, PageIndex, filesystem) are mocked so that
tests run without a live Ollama server.

Naming conventions
------------------
- ``mock_llm``        — ``MagicMock`` satisfying ``LLMClientProtocol``
- ``mock_agent``      — ``MagicMock`` ``ProductAgent`` returning canned responses
- ``sample_registry`` — pre-populated ``AgentRegistry`` with two mock agents
- ``temp_workspace``  — a temporary directory for ``SessionManager``
"""
from __future__ import annotations

from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from multi_agent.models import AgentResult, ConversationMessage, ProductConfig
from multi_agent.registry import AgentRegistry
from multi_agent.session import SessionManager
from multi_agent.state import ChatState, make_initial_state

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

OLAMONEY_ANSWER = "OlaMoney cashback on Ola rides is 7%, capped at ₹500 per month."
PHONEPE_ANSWER = "PhonePe cashback varies by offer — up to 10% on qualifying transactions."


# ---------------------------------------------------------------------------
# LLM mock
# ---------------------------------------------------------------------------


def _make_ollama_response(content: str = "", tool_name: str = "", tool_args: dict | None = None):
    """Build a minimal mock ollama.ChatResponse."""
    response = MagicMock()
    response.message.content = content
    if tool_name:
        tool_call = MagicMock()
        tool_call.function.name = tool_name
        tool_call.function.arguments = tool_args or {}
        response.message.tool_calls = [tool_call]
    else:
        response.message.tool_calls = None
    return response


@pytest.fixture
def mock_llm():
    """Return a mock LLM client that always routes to 'olamoney'."""
    llm = MagicMock()
    llm.model = "mistral"
    llm.base_url = "http://localhost:11434"
    llm.is_running.return_value = True
    llm.ensure_model_available.return_value = None
    llm.estimate_tokens.return_value = 10

    # Default routing: route to olamoney.
    routing_response = _make_ollama_response(
        tool_name="route_query",
        tool_args={"target_agents": ["olamoney"], "rationale": "OlaMoney question"},
    )
    llm.chat.return_value = routing_response
    return llm


@pytest.fixture
def mock_llm_multi():
    """Return a mock LLM client that routes to both olamoney and phonepe."""
    llm = MagicMock()
    llm.model = "mistral"
    llm.base_url = "http://localhost:11434"
    llm.is_running.return_value = True
    llm.ensure_model_available.return_value = None

    routing_response = _make_ollama_response(
        tool_name="route_query",
        tool_args={
            "target_agents": ["olamoney", "phonepe"],
            "rationale": "Query mentions both products",
        },
    )
    llm.chat.return_value = routing_response
    return llm


@pytest.fixture
def mock_llm_fallback():
    """Return a mock LLM that routes to no agents (fallback)."""
    llm = MagicMock()
    llm.model = "mistral"
    llm.base_url = "http://localhost:11434"
    llm.is_running.return_value = True
    llm.ensure_model_available.return_value = None

    routing_response = _make_ollama_response(
        tool_name="route_query",
        tool_args={"target_agents": [], "rationale": "Off-topic query"},
    )
    llm.chat.return_value = routing_response
    return llm


# ---------------------------------------------------------------------------
# ProductAgent mock
# ---------------------------------------------------------------------------


def _make_mock_agent(product_name: str, display_name: str, answer: str) -> MagicMock:
    """Create a mock ``ProductAgent`` that returns a canned ``AgentResult``."""
    agent = MagicMock()
    agent.product_name = product_name
    agent.display_name = display_name
    agent.description = f"{display_name} services description."
    agent.is_ready = True
    agent.doc_ids = ["fake-doc-id-1"]
    agent.query.return_value = AgentResult(
        product_name=product_name,
        answer=answer,
        citations=[],
        turns_used=2,
        error=None,
    )
    return agent


@pytest.fixture
def mock_olamoney_agent():
    return _make_mock_agent("olamoney", "OlaMoney", OLAMONEY_ANSWER)


@pytest.fixture
def mock_phonepe_agent():
    return _make_mock_agent("phonepe", "PhonePe", PHONEPE_ANSWER)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_registry(mock_olamoney_agent, mock_phonepe_agent):
    """Registry with two mock agents, no real initialization."""
    registry = AgentRegistry()
    registry._agents["olamoney"] = mock_olamoney_agent
    registry._agents["phonepe"] = mock_phonepe_agent
    return registry


# ---------------------------------------------------------------------------
# Session manager (temp directory)
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_workspace(tmp_path: Path) -> Path:
    """Return a temporary workspace directory."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


@pytest.fixture
def session_manager(temp_workspace: Path) -> SessionManager:
    """Return a ``SessionManager`` backed by a temporary directory."""
    return SessionManager(
        workspace_dir=temp_workspace,
        max_history_turns=10,
        persist=True,
    )


# ---------------------------------------------------------------------------
# Sample state
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_state() -> ChatState:
    """Return a minimal initial ``ChatState``."""
    return make_initial_state(
        session_id="test-session-001",
        query="What is OlaMoney cashback?",
    )
