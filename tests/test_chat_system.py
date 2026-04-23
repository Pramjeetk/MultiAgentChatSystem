"""End-to-end tests for ChatSystem using mocked components.

These tests validate the full graph execution path without a live Ollama server
by injecting mocked LLM clients, ProductAgents, and SessionManagers.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from multi_agent.chat_system import ChatSystem
from multi_agent.models import AgentResult, ProductConfig
from multi_agent.registry import AgentRegistry
from multi_agent.session import SessionManager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_system(registry, mock_llm, session_manager):
    """Construct a ChatSystem with injected mock dependencies."""
    return ChatSystem(
        registry=registry,
        llm_client=mock_llm,
        session_manager=session_manager,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestChatSystemSingleAgent:
    def test_single_agent_routing_returns_answer(
        self, sample_registry, mock_llm, session_manager
    ):
        system = _build_system(sample_registry, mock_llm, session_manager)
        response = system.chat(session_id="s1", query="What is OlaMoney cashback?")

        assert response.answer
        assert response.session_id == "s1"
        assert len(response.agent_results) >= 1

    def test_response_sources_not_empty_on_success(
        self, sample_registry, mock_llm, session_manager
    ):
        system = _build_system(sample_registry, mock_llm, session_manager)
        response = system.chat(session_id="s1", query="What is OlaMoney cashback?")

        assert len(response.sources_used) > 0

    def test_session_history_is_persisted(
        self, sample_registry, mock_llm, session_manager
    ):
        system = _build_system(sample_registry, mock_llm, session_manager)
        system.chat(session_id="persist-s1", query="What is cashback?")

        history = session_manager.get_history("persist-s1")
        assert len(history) >= 1


class TestChatSystemFallback:
    def test_off_topic_query_returns_fallback_answer(
        self, sample_registry, mock_llm_fallback, session_manager
    ):
        system = _build_system(sample_registry, mock_llm_fallback, session_manager)
        response = system.chat(session_id="s2", query="What is the weather today?")

        assert response.answer
        assert response.sources_used == []


class TestChatSystemMultiAgent:
    def test_multi_agent_query_aggregates_results(
        self, sample_registry, mock_llm_multi, session_manager
    ):
        # Make the aggregate LLM call return a synthesized answer.
        synthesized = "OlaMoney offers 7%; PhonePe offers up to 10%."
        mock_llm_multi.complete = MagicMock(return_value=synthesized)

        system = _build_system(sample_registry, mock_llm_multi, session_manager)
        response = system.chat(
            session_id="s3", query="Compare OlaMoney and PhonePe cashback"
        )

        assert response.answer
        assert len(response.agent_results) >= 1


class TestChatSystemHealthCheck:
    def test_health_check_returns_dict(self, sample_registry, mock_llm, session_manager):
        system = _build_system(sample_registry, mock_llm, session_manager)
        health = system.health_check()

        assert isinstance(health, dict)
        assert "ollama" in health
        assert "model" in health
        assert "agents_ready" in health

    def test_health_check_agents_ready_true_when_agents_ready(
        self, sample_registry, mock_llm, session_manager
    ):
        system = _build_system(sample_registry, mock_llm, session_manager)
        health = system.health_check()
        assert health["agents_ready"] is True


class TestChatSystemListProducts:
    def test_list_products_returns_all_agents(
        self, sample_registry, mock_llm, session_manager
    ):
        system = _build_system(sample_registry, mock_llm, session_manager)
        products = system.list_products()

        slugs = [p["product_name"] for p in products]
        assert "olamoney" in slugs
        assert "phonepe" in slugs

    def test_list_products_includes_required_fields(
        self, sample_registry, mock_llm, session_manager
    ):
        system = _build_system(sample_registry, mock_llm, session_manager)
        products = system.list_products()

        for p in products:
            assert "product_name" in p
            assert "display_name" in p
            assert "description" in p
            assert "is_ready" in p


class TestChatSystemFromProductConfigs:
    def test_from_product_configs_with_no_initialize(self, tmp_path, mock_llm):
        """Test factory without triggering real indexing."""
        configs = [
            ProductConfig(
                product_name="olamoney",
                display_name="OlaMoney",
                description="Wallet",
                document_paths=[],
                workspace_dir=tmp_path / "olamoney",
            )
        ]
        system = ChatSystem.from_product_configs(
            configs,
            llm_client=mock_llm,
            auto_initialize=False,
        )
        assert system is not None
        products = system.list_products()
        assert len(products) == 1
        assert products[0]["product_name"] == "olamoney"
