"""Tests for the conditional edge function route_after_orchestrate."""
from __future__ import annotations

import pytest
from langgraph.types import Send

from multi_agent.graph.edges import route_after_orchestrate
from multi_agent.state import make_initial_state


def _state_with_targets(targets: list, error=None):
    state = make_initial_state("s1", "test query")
    state["target_agents"] = targets
    state["routing_rationale"] = "test"
    state["is_multi_agent"] = len(targets) > 1
    state["error"] = error
    return state


class TestRouteAfterOrchestrate:
    def test_empty_targets_routes_to_fallback(self):
        state = _state_with_targets([])
        result = route_after_orchestrate(state)
        assert result == "fallback"

    def test_error_routes_to_fallback(self):
        state = _state_with_targets(["olamoney"], error="LLM failed")
        result = route_after_orchestrate(state)
        assert result == "fallback"

    def test_single_target_returns_string(self):
        state = _state_with_targets(["olamoney"])
        result = route_after_orchestrate(state)
        assert result == "agent_olamoney"

    def test_multiple_targets_returns_list_of_sends(self):
        state = _state_with_targets(["olamoney", "phonepe"])
        result = route_after_orchestrate(state)
        assert isinstance(result, list)
        assert len(result) == 2
        # Each entry should be a Send object.
        for item in result:
            assert isinstance(item, Send)

    def test_send_objects_target_correct_nodes(self):
        state = _state_with_targets(["olamoney", "phonepe"])
        result = route_after_orchestrate(state)
        node_names = [s.node for s in result]
        assert "agent_olamoney" in node_names
        assert "agent_phonepe" in node_names

    def test_three_targets_produce_three_sends(self):
        state = _state_with_targets(["a", "b", "c"])
        result = route_after_orchestrate(state)
        assert len(result) == 3

    def test_none_error_with_targets_does_not_fallback(self):
        state = _state_with_targets(["olamoney"], error=None)
        result = route_after_orchestrate(state)
        assert result == "agent_olamoney"
