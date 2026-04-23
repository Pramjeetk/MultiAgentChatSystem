"""LangGraph state schema for MultiAgentChatSystem.

``ChatState`` is the single source of truth passed between all graph nodes.
It is a ``TypedDict`` (not a Pydantic model) because LangGraph requires
``TypedDict`` for its state management and reducer annotations.

Reducer annotations
-------------------
Fields annotated with ``Annotated[List[T], operator.add]`` use the built-in
list concatenation reducer.  This is the correct LangGraph pattern for fields
updated by parallel fan-out branches — each branch appends its own entries and
LangGraph merges them automatically without race conditions.

Mutability contract
-------------------
- Input fields (``session_id``, ``query``): set by the caller, never mutated.
- ``history`` and ``agent_results``: append-only via reducer.
- All other fields: written exactly once by the designated node.
"""
from __future__ import annotations

import operator
from typing import Annotated, List, Optional

from typing_extensions import TypedDict

from multi_agent.models import AgentResult, ConversationMessage


class AgentResultEntry(TypedDict):
    """In-state representation of one product agent's result.

    Mirrors ``AgentResult`` but as a plain TypedDict so it survives LangGraph's
    JSON serialisation boundary (Pydantic models are not serialisable by default
    in all LangGraph checkpointers).
    """

    product_name: str
    answer: str
    citations: List[dict]
    turns_used: int
    error: Optional[str]
    message_type: str
    data: Optional[dict]


class ChatState(TypedDict):
    """Typed state carried through the MultiAgentChatSystem graph.

    Fields are grouped by lifecycle phase:

    Input (set by caller)
    ~~~~~~~~~~~~~~~~~~~~~
    session_id : str
        Unique identifier for the conversation session.  Used by SessionManager
        to load and persist history.
    query : str
        The current user question, unchanged throughout graph execution.

    Conversation history (append-only reducer)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    history : List[ConversationMessage]
        Running conversation log.  ``operator.add`` reducer means each node
        appends to this list; LangGraph merges parallel branch contributions
        without data loss or ordering conflicts.

    Routing (written by ``orchestrate`` node)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    target_agents : List[str]
        Product name slugs of agents to invoke.  Empty list triggers fallback.
    routing_rationale : str
        LLM's free-text explanation of the routing decision (debug / logging).
    is_multi_agent : bool
        Pre-computed flag: ``True`` when ``len(target_agents) > 1``.

    Agent outputs (append-only reducer)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    agent_results : List[AgentResultEntry]
        One entry per product agent that ran.  ``operator.add`` reducer makes
        parallel agent nodes safe — each appends one entry independently.

    Final response (written by ``aggregate`` or ``fallback`` node)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    final_answer : str
        The user-facing answer ready to return to the caller.
    sources_used : List[str]
        Product slugs whose knowledge contributed to ``final_answer``.

    Error (written on infrastructure failure)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    error : Optional[str]
        Set only when an unrecoverable infrastructure error occurred (e.g.
        Ollama unreachable).  Per-agent errors live in ``AgentResultEntry.error``
        and do not set this field.
    """

    # ── Input ─────────────────────────────────────────────────────────────────
    session_id: str
    query: str
    product_filter: Optional[str]

    # ── Conversation history (append-only, reducer) ───────────────────────────
    history: Annotated[List[ConversationMessage], operator.add]

    # ── Routing decision ──────────────────────────────────────────────────────
    target_agents: List[str]
    routing_rationale: str
    is_multi_agent: bool

    # ── Agent results (append-only, reducer) ─────────────────────────────────
    agent_results: Annotated[List[AgentResultEntry], operator.add]

    # ── Final response ────────────────────────────────────────────────────────
    final_answer: str
    sources_used: List[str]

    # ── Error ─────────────────────────────────────────────────────────────────
    error: Optional[str]

    # ── Mismatch flag (set by orchestrate when query belongs to another agent) ─
    product_mismatch: Optional[bool]


def make_initial_state(
    session_id: str,
    query: str,
    history: Optional[List[ConversationMessage]] = None,
    product_filter: Optional[str] = None,
) -> ChatState:
    """Construct a fresh ``ChatState`` for a new graph invocation.

    All optional fields are initialised to safe zero-values so downstream
    nodes can read them unconditionally.

    Args:
        session_id: Caller-supplied session identifier.
        query: The user's current question.
        history: Conversation history loaded from ``SessionManager``.
                 Defaults to an empty list if not provided.
        product_filter: If set, the orchestrate node bypasses LLM routing and
                        routes directly to this product agent.

    Returns:
        A fully initialised ``ChatState`` ready for ``graph.invoke()``.
    """
    return ChatState(
        session_id=session_id,
        query=query,
        history=history or [],
        product_filter=product_filter,
        target_agents=[],
        routing_rationale="",
        is_multi_agent=False,
        agent_results=[],
        final_answer="",
        sources_used=[],
        error=None,
        product_mismatch=False,
    )
