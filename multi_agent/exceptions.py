"""Typed exception hierarchy for MultiAgentChatSystem.

All public exceptions inherit from ``MultiAgentError``.

rag_system exceptions (LLMConnectionError, IndexingError, etc.) are not
re-exported here — callers that need them import from ``rag_system.exceptions``
directly.  This keeps the hierarchy clean and avoids implicit coupling.
"""
from __future__ import annotations


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class MultiAgentError(Exception):
    """Base class for all multi_agent exceptions."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class RegistryError(MultiAgentError):
    """Agent registry is in an invalid state."""


class ProductAgentNotFoundError(RegistryError, KeyError):
    """Requested product_name is not registered in the AgentRegistry.

    Inherits ``KeyError`` so existing ``except KeyError`` blocks continue to work.
    """


class ProductAgentInitError(RegistryError):
    """Agent failed to initialize (indexing documents failed for all documents).

    Raised by ``AgentRegistry.initialize_all()`` when an agent cannot index
    any documents — it would have no knowledge to answer queries with.
    """


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


class RoutingError(MultiAgentError):
    """Orchestrator could not determine a valid routing decision.

    Raised when the LLM response is unparseable AND the JSON fallback also
    fails.  Normal "no matching agent" cases route to the fallback node instead
    of raising.
    """


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


class SessionError(MultiAgentError):
    """Session store operation failed (I/O error, corrupt data, etc.)."""


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class GraphBuildError(MultiAgentError):
    """LangGraph StateGraph could not be compiled.

    Typically caused by referencing an unregistered node name in an edge
    definition or a type mismatch in the state schema.
    """
