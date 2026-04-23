"""Pydantic v2 domain models for MultiAgentChatSystem.

All models are pure data contracts — zero business logic lives here.

Immutability
------------
``AgentResult``, ``AggregatedResult``, and ``ChatResponse`` are frozen because
they are outputs — read-only value objects passed between nodes and returned to
callers.  ``ProductConfig`` is mutable because it may be built incrementally.

Datetime
--------
All ``datetime`` fields use timezone-aware UTC to be compatible with Python 3.12+
which deprecated ``datetime.utcnow()``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Configuration model
# ---------------------------------------------------------------------------


@dataclass
class ProductConfig:
    """Configuration for a single product agent.

    Used as the input spec to ``ProductAgent.__init__``.  All indexing
    decisions are derived from these fields.

    Attributes:
        product_name:   Canonical slug used as a routing key (e.g. ``"olamoney"``).
                        Must be lowercase, no spaces — used as a directory name
                        and LangGraph node name.
        display_name:   Human-readable product name (e.g. ``"OlaMoney"``).
        description:    1–2 sentence description shown to the routing LLM to
                        help it decide whether this agent is relevant.
        document_paths: List of PDF or Markdown files to index for this product.
        workspace_dir:  Per-product workspace directory for indexed doc storage.
                        Defaults to ``./workspace/<product_name>/`` if not set.
        system_prompt:  Optional override for the agent's system prompt.
                        If empty, a generic support persona is generated.
    """

    product_name: str
    display_name: str
    description: str
    document_paths: List[Path]
    workspace_dir: Path = field(default_factory=Path)
    system_prompt: str = ""
    agent_type: str = "rag"

    def __post_init__(self) -> None:
        """Resolve workspace_dir to a non-empty Path."""
        if not self.workspace_dir or str(self.workspace_dir) == ".":
            self.workspace_dir = Path("./workspace") / self.product_name


# ---------------------------------------------------------------------------
# Agent result models
# ---------------------------------------------------------------------------


class AgentResult(BaseModel):
    """The output of a single product agent for one query.

    Frozen — treat as an immutable value object.
    """

    model_config = ConfigDict(frozen=True)

    product_name: str
    """The slug of the product agent that produced this result."""

    answer: str
    """Natural language answer from the RAG agent."""

    citations: List[dict] = Field(default_factory=list)
    """Page-level citations extracted by the ReAct loop.
    Each entry is a dict with ``page`` (int) and ``excerpt`` (str).
    """

    turns_used: int = 0
    """Number of ReAct loop iterations consumed."""

    error: Optional[str] = None
    """Populated when the agent failed; ``None`` on success.
    The ``answer`` field contains a user-facing error message when this is set.
    """

    message_type: str = "text"
    """Rendering hint for the UI.  Values: ``"text"``, ``"ride_list"``,
    ``"upload_prompt"``, ``"refund_success"``, ``"refund_failure"``."""

    data: Optional[dict] = None
    """Structured payload accompanying special message types (e.g. ride cards)."""

    @property
    def succeeded(self) -> bool:
        """Return ``True`` if the agent completed without error."""
        return self.error is None


# ---------------------------------------------------------------------------
# Conversation memory
# ---------------------------------------------------------------------------


class ConversationMessage(BaseModel):
    """A single turn in a conversation session.

    Used both in the LangGraph state (as a snapshot) and in the SessionManager
    (as persisted history).
    """

    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant", "system"]
    """Standard OpenAI role."""

    content: str
    """Text content of the message."""

    agent: str = ""
    """Product slug of the agent that produced this message (empty for user/system)."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """ISO-8601 UTC timestamp, set at message creation."""


# ---------------------------------------------------------------------------
# Routing decision
# ---------------------------------------------------------------------------


class RoutingDecision(BaseModel):
    """Structured routing output produced by the orchestrate node.

    Parsed from the LLM tool call response.  Validated before being written
    to ``ChatState``.

    Frozen — produced once per query, never mutated.
    """

    model_config = ConfigDict(frozen=True)

    target_agents: List[str]
    """Ordered list of product_name slugs to route to.  Empty means fallback."""

    rationale: str = ""
    """Free-text explanation from the LLM, useful for debugging."""


# ---------------------------------------------------------------------------
# Public API response
# ---------------------------------------------------------------------------


class ChatResponse(BaseModel):
    """The final response returned from ``ChatSystem.chat()``.

    This is the only object that crosses the system boundary into caller code.
    Frozen — treat as a read-only result.
    """

    model_config = ConfigDict(frozen=True)

    answer: str
    """The final user-facing answer."""

    sources_used: List[str]
    """Product slugs whose knowledge contributed to the answer."""

    session_id: str
    """Session identifier for conversation continuity."""

    routing_rationale: str = ""
    """LLM's routing reasoning, forwarded for debugging / UI display."""

    agent_results: List[AgentResult] = Field(default_factory=list)
    """Per-agent results, useful for debugging multi-agent responses."""

    message_type: str = "text"
    """Forwarded from the primary agent result for UI rendering hints."""

    data: Optional[dict] = None
    """Forwarded from the primary agent result for structured UI payloads."""
