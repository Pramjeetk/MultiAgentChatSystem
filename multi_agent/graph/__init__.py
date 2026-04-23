"""LangGraph graph builder for MultiAgentChatSystem.

``build_graph()`` is the sole public export.  It wires together:
- Static nodes: ``orchestrate``, ``aggregate``, ``fallback``
- Dynamic agent nodes: one per registered product agent
- Conditional edges from ``orchestrate`` via ``route_after_orchestrate``

Graph topology
--------------
::

    START
      └─→ [orchestrate]
               │
               └─→ route_after_orchestrate()
                        ├─→ "fallback"                 → END
                        ├─→ "agent_{name}"             → [aggregate] → END
                        └─→ [Send("agent_A"),
                             Send("agent_B"), ...]     → [aggregate] → END
                              (parallel fan-out)

All agent nodes have an unconditional edge to ``aggregate``, which acts as
the join point after both single-agent and multi-agent execution.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from multi_agent.exceptions import GraphBuildError
from multi_agent.graph.edges import route_after_orchestrate
from multi_agent.graph.nodes import (
    make_aggregate_node,
    make_fallback_node,
    make_orchestrate_node,
    make_product_agent_node,
)
from multi_agent.interfaces import LLMClientProtocol
from multi_agent.logger import get_logger
from multi_agent.registry import AgentRegistry
from multi_agent.session import SessionManager
from multi_agent.state import ChatState

logger = get_logger(__name__)


def build_graph(
    registry: AgentRegistry,
    llm_client: LLMClientProtocol,
    session_manager: SessionManager,
):
    """Compile and return the MultiAgentChatSystem ``StateGraph``.

    The graph is rebuilt each time this function is called (typically once at
    application startup).  Agent nodes are generated dynamically from the
    registry, so new products can be added by registering agents before
    calling this function — no code changes required.

    Args:
        registry:        Populated ``AgentRegistry`` (all agents registered
                         and initialised before calling this).
        llm_client:      LLM client used by the ``orchestrate`` and
                         ``aggregate`` nodes.
        session_manager: Session store used by the ``orchestrate`` node to
                         load and persist conversation history.

    Returns:
        A compiled LangGraph ``CompiledStateGraph`` ready for ``.invoke()``.

    Raises:
        GraphBuildError: If LangGraph raises during compilation (e.g. a node
                         name referenced in an edge is not registered).
    """
    if not registry.agents:
        raise GraphBuildError(
            "AgentRegistry is empty.  Register at least one ProductAgent before "
            "building the graph."
        )

    try:
        builder = StateGraph(ChatState)

        # -- Static nodes --------------------------------------------------
        builder.add_node(
            "orchestrate",
            make_orchestrate_node(registry, llm_client, session_manager),
        )
        builder.add_node("fallback", make_fallback_node())
        builder.add_node("aggregate", make_aggregate_node(llm_client))

        # -- Dynamic agent nodes -------------------------------------------
        for name, agent in registry.agents.items():
            node_name = f"agent_{name}"
            builder.add_node(node_name, make_product_agent_node(agent))
            # Every agent node feeds into the aggregate join point.
            builder.add_edge(node_name, "aggregate")
            logger.debug("Added node '%s' → 'aggregate'.", node_name)

        # -- Edges ---------------------------------------------------------
        builder.add_edge(START, "orchestrate")
        builder.add_conditional_edges("orchestrate", route_after_orchestrate)
        builder.add_edge("aggregate", END)
        builder.add_edge("fallback", END)

        compiled = builder.compile()
        logger.info(
            "Graph compiled with %d product agent node(s): [%s].",
            len(registry.agents),
            ", ".join(f"agent_{n}" for n in registry.agents),
        )
        return compiled

    except GraphBuildError:
        raise
    except Exception as exc:
        raise GraphBuildError(f"Failed to compile LangGraph: {exc}") from exc
