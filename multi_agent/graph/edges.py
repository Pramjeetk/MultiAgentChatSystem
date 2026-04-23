"""Conditional edge functions for the MultiAgentChatSystem LangGraph.

``route_after_orchestrate`` is the sole conditional edge in the graph.  It
reads the routing decision from ``ChatState`` and returns either:

- A single node name (string) for single-agent routing.
- A list of ``Send`` objects for parallel multi-agent fan-out.
- The literal ``"fallback"`` string when no agent matched or an error occurred.

The ``Send`` API (``langgraph.types.Send``) is the correct LangGraph mechanism
for parallel fan-out.  Each ``Send(node_name, state)`` dispatches a copy of
the current state to the named node.  Return values from parallel branches are
merged into the main state via the reducer functions defined in ``ChatState``.
"""
from __future__ import annotations

from typing import Union

from langgraph.types import Send

from multi_agent.logger import get_logger
from multi_agent.state import ChatState

logger = get_logger(__name__)


def route_after_orchestrate(state: ChatState) -> Union[str, list]:
    """Determine the next node(s) based on the orchestrate node's output.

    Called by LangGraph as the condition function for the conditional edges
    originating from the ``orchestrate`` node.

    Logic:
    - Error or empty ``target_agents`` → ``"fallback"``
    - Single agent                     → ``"agent_{name}"`` (string)
    - Multiple agents                  → ``[Send("agent_{name}", state), ...]``

    Args:
        state: Current ``ChatState`` after the ``orchestrate`` node has run.

    Returns:
        A node name string (single-agent or fallback) or a list of ``Send``
        objects (multi-agent parallel fan-out).
    """
    if state.get("error") or not state.get("target_agents"):
        logger.info(
            "Routing → fallback (error=%s, target_agents=%s)",
            state.get("error"),
            state.get("target_agents"),
        )
        return "fallback"

    targets = state["target_agents"]

    if len(targets) == 1:
        node_name = f"agent_{targets[0]}"
        logger.info("Routing → %s (single-agent)", node_name)
        return node_name

    # Multi-agent: fan out in parallel using Send.
    sends = [Send(f"agent_{name}", state) for name in targets]
    logger.info(
        "Routing → parallel fan-out to [%s]",
        ", ".join(f"agent_{t}" for t in targets),
    )
    return sends
