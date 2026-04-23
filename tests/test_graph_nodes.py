"""Tests for LangGraph node factory functions in multi_agent.graph.nodes."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from multi_agent.graph.nodes import (
    make_aggregate_node,
    make_fallback_node,
    make_orchestrate_node,
    make_product_agent_node,
)
from multi_agent.models import AgentResult, ConversationMessage
from multi_agent.state import AgentResultEntry, make_initial_state

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agent_result_entry(product_name: str, answer: str, error=None) -> AgentResultEntry:
    return {
        "product_name": product_name,
        "answer": answer,
        "citations": [],
        "turns_used": 2,
        "error": error,
    }


# ---------------------------------------------------------------------------
# orchestrate node
# ---------------------------------------------------------------------------


class TestOrchestrateNode:
    def test_routes_to_single_agent(
        self, sample_registry, mock_llm, session_manager
    ):
        node_fn = make_orchestrate_node(sample_registry, mock_llm, session_manager)
        state = make_initial_state("s1", "What is OlaMoney cashback?")
        result = node_fn(state)

        assert "olamoney" in result["target_agents"]
        assert result["is_multi_agent"] is False
        assert result["error"] is None

    def test_unknown_agent_names_are_dropped(
        self, sample_registry, session_manager
    ):
        llm = MagicMock()
        llm.model = "mistral"
        tool_call = MagicMock()
        tool_call.function.name = "route_query"
        tool_call.function.arguments = {
            "target_agents": ["olamoney", "UNKNOWN_AGENT"],
            "rationale": "test",
        }
        response = MagicMock()
        response.message.tool_calls = [tool_call]
        response.message.content = ""
        llm.chat.return_value = response

        node_fn = make_orchestrate_node(sample_registry, llm, session_manager)
        state = make_initial_state("s1", "test query")
        result = node_fn(state)

        assert "UNKNOWN_AGENT" not in result["target_agents"]
        assert "olamoney" in result["target_agents"]

    def test_llm_failure_sets_error_and_empty_targets(
        self, sample_registry, session_manager
    ):
        llm = MagicMock()
        llm.chat.side_effect = ConnectionError("Ollama unreachable")

        node_fn = make_orchestrate_node(sample_registry, llm, session_manager)
        state = make_initial_state("s1", "test")
        result = node_fn(state)

        assert result["error"] is not None
        assert result["target_agents"] == []

    def test_history_appended_with_user_message(
        self, sample_registry, mock_llm, session_manager
    ):
        node_fn = make_orchestrate_node(sample_registry, mock_llm, session_manager)
        state = make_initial_state("s1", "What is OlaMoney cashback?")
        result = node_fn(state)

        assert len(result["history"]) >= 1
        user_msgs = [m for m in result["history"] if m.role == "user"]
        assert len(user_msgs) == 1
        assert user_msgs[0].content == "What is OlaMoney cashback?"


# ---------------------------------------------------------------------------
# product_agent_node
# ---------------------------------------------------------------------------


class TestProductAgentNode:
    def test_successful_agent_result(self, mock_olamoney_agent):
        node_fn = make_product_agent_node(mock_olamoney_agent)
        state = make_initial_state("s1", "What is cashback?")
        result = node_fn(state)

        assert len(result["agent_results"]) == 1
        entry = result["agent_results"][0]
        assert entry["product_name"] == "olamoney"
        assert entry["error"] is None
        assert "cashback" in entry["answer"].lower() or entry["answer"]

    def test_agent_error_still_returns_entry(self, mock_olamoney_agent):
        # Make query() return a failed result.
        mock_olamoney_agent.query.return_value = AgentResult(
            product_name="olamoney",
            answer="Error occurred",
            error="timeout",
        )
        node_fn = make_product_agent_node(mock_olamoney_agent)
        state = make_initial_state("s1", "test")
        result = node_fn(state)

        entry = result["agent_results"][0]
        assert entry["error"] == "timeout"


# ---------------------------------------------------------------------------
# aggregate node
# ---------------------------------------------------------------------------


class TestAggregateNode:
    def test_single_successful_result_no_llm_call(self, mock_llm):
        node_fn = make_aggregate_node(mock_llm)
        state = make_initial_state("s1", "test")
        state["agent_results"] = [_agent_result_entry("olamoney", "OlaMoney answer")]

        result = node_fn(state)

        assert result["final_answer"] == "OlaMoney answer"
        assert result["sources_used"] == ["olamoney"]
        # No synthesis LLM call should be made.
        mock_llm.chat.assert_not_called()

    def test_multiple_results_calls_llm_for_synthesis(self, mock_llm):
        # Mock the complete() on the chat client.
        synthesized = "Combined answer from both agents."
        mock_llm.complete = MagicMock(return_value=synthesized)

        node_fn = make_aggregate_node(mock_llm)
        state = make_initial_state("s1", "compare both")
        state["agent_results"] = [
            _agent_result_entry("olamoney", "OlaMoney 7% cashback"),
            _agent_result_entry("phonepe", "PhonePe up to 10% cashback"),
        ]
        state["is_multi_agent"] = True

        result = node_fn(state)

        assert result["sources_used"] == ["olamoney", "phonepe"]
        assert len(result["final_answer"]) > 0

    def test_all_failed_returns_error_message(self, mock_llm):
        node_fn = make_aggregate_node(mock_llm)
        state = make_initial_state("s1", "test")
        state["agent_results"] = [
            _agent_result_entry("olamoney", "Failed", error="timeout"),
        ]

        result = node_fn(state)

        assert result["sources_used"] == []
        assert result["final_answer"]  # Should be a non-empty fallback message.

    def test_assistant_message_appended_to_history(self, mock_llm):
        node_fn = make_aggregate_node(mock_llm)
        state = make_initial_state("s1", "test")
        state["agent_results"] = [_agent_result_entry("olamoney", "The answer is X.")]

        result = node_fn(state)

        assert len(result["history"]) >= 1
        assistant_msgs = [m for m in result["history"] if m.role == "assistant"]
        assert len(assistant_msgs) == 1


# ---------------------------------------------------------------------------
# fallback node
# ---------------------------------------------------------------------------


class TestFallbackNode:
    def test_fallback_returns_scripted_message(self):
        node_fn = make_fallback_node()
        state = make_initial_state("s1", "What is the weather?")
        result = node_fn(state)

        assert result["final_answer"]
        assert result["sources_used"] == []

    def test_fallback_appends_assistant_message_to_history(self):
        node_fn = make_fallback_node()
        state = make_initial_state("s1", "off-topic")
        result = node_fn(state)

        assistant_msgs = [m for m in result["history"] if m.role == "assistant"]
        assert len(assistant_msgs) == 1
