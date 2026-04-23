"""LangGraph node factory functions for MultiAgentChatSystem.

Each ``make_*_node`` function closes over the dependencies it needs
(registry, LLM client, session manager) and returns a callable with the
signature ``(state: ChatState) -> dict`` as required by LangGraph.

Node responsibilities
---------------------
``orchestrate``
    Determines which product agents to invoke by calling Mistral with the
    routing tool definition.  Validates returned names against the registry.
    Falls back to ``"fallback"`` on LLM failure.

``agent_{product_name}``
    Calls the product agent's ``query()`` method and appends the result to
    ``agent_results`` via the state reducer.  Never raises.

``aggregate``
    Synthesizes responses from one or more agents.  Uses a plain Mistral chat
    call (no tools) only when multiple successful results need merging.

``fallback``
    Returns a scripted clarification message with no LLM call.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from multi_agent.graph.prompts import (
    ROUTING_TOOL_DEFINITION,
    build_aggregation_messages,
    build_routing_messages,
)
from multi_agent.interfaces import LLMClientProtocol
from multi_agent.logger import get_logger
from multi_agent.models import ConversationMessage
from multi_agent.product_agent import ProductAgent
from multi_agent.registry import AgentRegistry
from multi_agent.session import SessionManager
from multi_agent.state import AgentResultEntry, ChatState

logger = get_logger(__name__)

# Type alias for a LangGraph node callable.
NodeFn = Callable[[ChatState], Dict[str, Any]]


# ---------------------------------------------------------------------------
# Orchestrate node
# ---------------------------------------------------------------------------


def make_orchestrate_node(
    registry: AgentRegistry,
    llm_client: LLMClientProtocol,
    session_manager: SessionManager,
) -> NodeFn:
    """Return the ``orchestrate`` node function.

    The node:
    1. Loads session history from ``SessionManager``.
    2. Builds the routing prompt with product descriptions and history.
    3. Calls Mistral with the ``route_query`` tool definition.
    4. Validates the returned agent names against the registry.
    5. Appends the user query to the history snapshot in state.

    Args:
        registry:        Agent registry for name validation and descriptions.
        llm_client:      LLM client for the routing call.
        session_manager: Session store for loading conversation history.

    Returns:
        A node function ``(state: ChatState) -> dict``.
    """
    from multi_agent.config import settings  # noqa: PLC0415

    def orchestrate(state: ChatState) -> Dict[str, Any]:
        session_id = state["session_id"]
        query = state["query"]

        # Load history from session store so the routing LLM has context.
        history = session_manager.get_history(session_id)

        logger.info(
            "Orchestrate | session=%s | query=%s", session_id, query[:100]
        )

        target_agents: List[str] = []
        rationale: str = ""
        error: Optional[str] = None
        product_mismatch: bool = False

        product_filter = state.get("product_filter")

        # Short-circuit: caller specified a product explicitly (chip selection).
        if product_filter and product_filter in registry:
            if len(registry) == 1:
                # Only one agent registered — always route there.
                target_agents = [product_filter]
                rationale = f"product-filter short-circuit (single agent): {product_filter}"
                logger.info("Product filter set — routing directly to '%s'.", product_filter)
            else:
                # Multiple agents registered — run routing LLM to verify relevance.
                messages = build_routing_messages(
                    query=query,
                    descriptions=registry.descriptions,
                    history=history,
                    max_history_turns=settings.max_history_turns,
                )
                try:
                    response = llm_client.chat(messages=messages, tools=ROUTING_TOOL_DEFINITION)

                    if response.message.tool_calls:
                        args = response.message.tool_calls[0].function.arguments or {}
                        raw_targets = args.get("target_agents", [])
                        rationale = args.get("rationale", "")
                    else:
                        content = response.message.content or ""
                        raw_targets, rationale = _parse_routing_content(content)

                    valid_targets = [n for n in raw_targets if n in registry]
                    valid_targets = valid_targets[: settings.routing_max_agents]

                    if valid_targets and product_filter not in valid_targets:
                        # LLM confidently chose a different agent — flag as mismatch.
                        logger.info(
                            "Product filter '%s' does not match routing result %s — mismatch.",
                            product_filter,
                            valid_targets,
                        )
                        target_agents = []
                        product_mismatch = True
                        rationale = (
                            f"mismatch: filter={product_filter}, routed={valid_targets}"
                        )
                    else:
                        # LLM agrees or returned nothing — honour the filter.
                        target_agents = [product_filter]
                        rationale = rationale or f"product-filter confirmed: {product_filter}"
                        logger.info(
                            "Product filter '%s' confirmed by routing LLM.", product_filter
                        )

                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "Routing LLM call failed during filter check: %s", exc, exc_info=True
                    )
                    # Benefit of the doubt — route to selected product.
                    target_agents = [product_filter]
                    rationale = f"product-filter fallback (routing error): {product_filter}"

        # Short-circuit: when only one agent is registered there is nothing to
        # decide — route every query directly to that agent without an LLM call.
        elif len(registry) == 1:
            target_agents = list(registry.product_names)
            rationale = "single-agent short-circuit"
            logger.info("Single-agent registry — bypassing routing LLM.")
        else:
            # Build routing messages.
            messages = build_routing_messages(
                query=query,
                descriptions=registry.descriptions,
                history=history,
                max_history_turns=settings.max_history_turns,
            )

            try:
                response = llm_client.chat(messages=messages, tools=ROUTING_TOOL_DEFINITION)

                if response.message.tool_calls:
                    # Preferred path: structured tool call.
                    args = response.message.tool_calls[0].function.arguments or {}
                    raw_targets = args.get("target_agents", [])
                    rationale = args.get("rationale", "")
                else:
                    # Fallback: try to parse JSON from content.
                    content = response.message.content or ""
                    logger.debug("No tool call — attempting JSON parse of content.")
                    raw_targets, rationale = _parse_routing_content(content)

                # Validate names against registry — silently drop unknowns.
                valid_targets = []
                for name in raw_targets:
                    if name in registry:
                        valid_targets.append(name)
                    else:
                        logger.warning(
                            "Routing returned unknown agent '%s'; dropping.", name
                        )

                # Respect routing_max_agents cap.
                target_agents = valid_targets[: settings.routing_max_agents]

            except Exception as exc:  # noqa: BLE001
                logger.error("Routing LLM call failed: %s", exc, exc_info=True)
                error = f"Routing failed: {exc}"

        is_multi = len(target_agents) > 1

        logger.info(
            "Routing decision: targets=%s, multi=%s, rationale=%s",
            target_agents,
            is_multi,
            rationale[:120],
        )

        # Append the user query to history snapshot.
        user_msg = ConversationMessage(role="user", content=query)

        return {
            "target_agents": target_agents,
            "routing_rationale": rationale,
            "is_multi_agent": is_multi,
            "history": [user_msg],
            "error": error,
            "product_mismatch": product_mismatch,
        }

    return orchestrate


def _parse_routing_content(content: str) -> tuple[List[str], str]:
    """Attempt to extract routing decision from free-text LLM content.

    Called as a fallback when the model does not emit a tool call.

    Returns:
        ``(target_agents, rationale)`` — both empty on parse failure.
    """
    try:
        # Look for a JSON object in the content.
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(content[start:end])
            targets = data.get("target_agents", [])
            rationale = data.get("rationale", "")
            if isinstance(targets, list):
                return [str(t) for t in targets], str(rationale)
    except (json.JSONDecodeError, ValueError):
        pass
    logger.warning("Could not parse routing decision from content: %s", content[:200])
    return [], ""


# ---------------------------------------------------------------------------
# Product agent node factory
# ---------------------------------------------------------------------------


def make_product_agent_node(agent: ProductAgent) -> NodeFn:
    """Return a node function that queries *agent* with the current state's query.

    The node appends one ``AgentResultEntry`` to ``agent_results`` (which uses
    an ``operator.add`` reducer, so parallel fan-out branches accumulate safely).

    Args:
        agent: The ``ProductAgent`` instance to wrap.

    Returns:
        A node function ``(state: ChatState) -> dict``.
    """

    def product_agent_node(state: ChatState) -> Dict[str, Any]:
        query = state["query"]
        history = state.get("history", [])
        session_id = state.get("session_id", "")

        logger.info("Agent node '%s' | query=%s", agent.product_name, query[:100])

        result = agent.query(question=query, history=history, session_id=session_id)

        entry: AgentResultEntry = {
            "product_name": result.product_name,
            "answer": result.answer,
            "citations": result.citations,
            "turns_used": result.turns_used,
            "error": result.error,
            "message_type": result.message_type,
            "data": result.data,
        }

        logger.info(
            "Agent '%s' completed (succeeded=%s, turns=%d).",
            agent.product_name,
            result.succeeded,
            result.turns_used,
        )

        return {"agent_results": [entry]}

    return product_agent_node


# ---------------------------------------------------------------------------
# Aggregate node
# ---------------------------------------------------------------------------


def make_aggregate_node(llm_client: LLMClientProtocol) -> NodeFn:
    """Return the ``aggregate`` node function.

    Synthesizes the answers from one or more product agents:

    - Single successful result  → returned directly (no LLM call).
    - Multiple successful results → Mistral synthesis call.
    - All results failed          → scripted error message.

    Args:
        llm_client: LLM client for the synthesis call (only used when
                    multiple agents succeeded).

    Returns:
        A node function ``(state: ChatState) -> dict``.
    """
    from multi_agent.llm import ChatOllamaClient  # noqa: PLC0415

    # Use the client if it already has .complete() (duck-typing, test-friendly).
    # Otherwise wrap in ChatOllamaClient.
    chat_client: Any
    if callable(getattr(llm_client, "complete", None)):
        chat_client = llm_client
    else:
        chat_client = ChatOllamaClient(
            base_url=getattr(llm_client, "base_url", None),
            model=getattr(llm_client, "model", None),
        )

    def aggregate(state: ChatState) -> Dict[str, Any]:
        query = state["query"]
        results: List[AgentResultEntry] = state.get("agent_results", [])

        successful = [r for r in results if r.get("error") is None]
        failed = [r for r in results if r.get("error") is not None]

        if failed:
            for r in failed:
                logger.warning(
                    "Agent '%s' failed: %s", r["product_name"], r["error"]
                )

        if not successful:
            # All agents failed.
            final_answer = (
                "I'm sorry, I encountered an issue while processing your question. "
                "Please try again or contact support. Let me know if you need anything else!"
            )
            sources: List[str] = []
        elif len(successful) == 1:
            # Single result — use it directly.
            final_answer = successful[0]["answer"]
            sources = [successful[0]["product_name"]]
        else:
            # Multiple results — synthesize with LLM.
            agent_answers = [
                {"product_name": r["product_name"], "answer": r["answer"]}
                for r in successful
            ]
            messages = build_aggregation_messages(query=query, agent_answers=agent_answers)
            try:
                final_answer = chat_client.complete(messages)
                logger.info(
                    "Aggregation complete. Answer: %d chars.", len(final_answer)
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Aggregation LLM call failed: %s", exc, exc_info=True)
                # Graceful degradation: concatenate answers.
                final_answer = "\n\n".join(r["answer"] for r in successful)
            sources = [r["product_name"] for r in successful]

        assistant_msg = ConversationMessage(role="assistant", content=final_answer)

        return {
            "final_answer": final_answer,
            "sources_used": sources,
            "history": [assistant_msg],
        }

    return aggregate


# ---------------------------------------------------------------------------
# Fallback node
# ---------------------------------------------------------------------------


def make_fallback_node() -> NodeFn:
    """Return the ``fallback`` node function.

    Invoked when:
    - No agents were matched by the routing decision.
    - The routing LLM call itself failed.

    The fallback is scripted — no LLM call — for reliability and speed.

    Returns:
        A node function ``(state: ChatState) -> dict``.
    """

    def fallback(state: ChatState) -> Dict[str, Any]:
        logger.info("Fallback node triggered for session=%s.", state.get("session_id"))

        if state.get("product_mismatch"):
            final_answer = (
                "It looks like your question isn't related to this issue type. "
                "Please type 'end chat' and select the right one."
            )
        else:
            final_answer = (
                "I wasn't able to identify which product your question relates to. "
                "Let me know if you need anything else!"
            )

        assistant_msg = ConversationMessage(role="assistant", content=final_answer)

        return {
            "final_answer": final_answer,
            "sources_used": [],
            "history": [assistant_msg],
        }

    return fallback
