"""ChatSystem — top-level public API for MultiAgentChatSystem.

``ChatSystem`` is the facade that callers interact with.  It wires together:
- ``AgentRegistry``     — product agents
- ``SessionManager``    — conversation history
- LangGraph graph       — routing + execution + aggregation
- ``OllamaClient``      — shared LLM client

Usage
-----
::

    from pathlib import Path
    from multi_agent.chat_system import ChatSystem
    from multi_agent.models import ProductConfig

    system = ChatSystem.from_product_configs([
        ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Ola Money wallet, cashback, and credit services.",
            document_paths=[Path("products/olamoney/docs/faq.md")],
        ),
        ProductConfig(
            product_name="phonepe",
            display_name="PhonePe",
            description="PhonePe UPI payments, wallet, and merchant services.",
            document_paths=[Path("products/phonepe/docs/faq.md")],
        ),
    ])

    response = system.chat(session_id="user-123", query="What is OlaMoney cashback?")
    print(response.answer)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from multi_agent.config import settings
from multi_agent.graph import build_graph
from multi_agent.interfaces import LLMClientProtocol
from multi_agent.logger import get_logger
from multi_agent.models import AgentResult, ChatResponse, ConversationMessage, ProductConfig
from multi_agent.registry import AgentRegistry
from multi_agent.session import SessionManager
from multi_agent.state import ChatState, make_initial_state

logger = get_logger(__name__)


class ChatSystem:
    """Facade for the multi-agent chat system.

    All public methods are thread-safe at the session level (enforced by
    ``SessionManager``'s per-session locking).

    Args:
        registry:        Populated and initialised ``AgentRegistry``.
        llm_client:      Optional pre-built LLM client (DI / testing).
        session_manager: Optional pre-built ``SessionManager`` (DI / testing).
    """

    def __init__(
        self,
        registry: AgentRegistry,
        *,
        llm_client: Optional[LLMClientProtocol] = None,
        session_manager: Optional[SessionManager] = None,
    ) -> None:
        from multi_agent.llm import OllamaClient  # noqa: PLC0415

        self._registry = registry
        self._llm: LLMClientProtocol = llm_client or OllamaClient()
        self._session_manager = session_manager or SessionManager(
            workspace_dir=Path(settings.workspace_dir),
            max_history_turns=settings.max_history_turns,
            persist=settings.session_persistence,
        )
        self._graph = build_graph(
            registry=self._registry,
            llm_client=self._llm,
            session_manager=self._session_manager,
        )
        logger.info(
            "ChatSystem ready. Agents: [%s].",
            ", ".join(registry.product_names),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        session_id: str,
        query: str,
        product_name: Optional[str] = None,
    ) -> ChatResponse:
        """Process a user query and return the system's response.

        Args:
            session_id:   Unique session identifier for conversation continuity.
            query:        The user's natural language question.
            product_name: If provided, bypass LLM routing and route directly to
                          this product agent.

        Returns:
            ``ChatResponse`` with the answer, sources, and debug metadata.
        """
        logger.info("chat | session=%s | query=%s", session_id, query[:120])

        # Load history for initial state construction.
        history = self._session_manager.get_history(session_id)
        initial_state: ChatState = make_initial_state(
            session_id=session_id,
            query=query,
            history=history,
            product_filter=product_name,
        )

        # Invoke the graph (synchronous).
        final_state: ChatState = self._graph.invoke(initial_state)

        # Persist updated history back to the session store.
        # The graph appended to state["history"] — save the new messages only
        # (those not already in the loaded history).
        new_messages = final_state.get("history", [])[len(history):]
        if new_messages:
            self._session_manager.append_history(session_id, new_messages)

        # Build agent_results list from state entries.
        agent_results: List[AgentResult] = [
            AgentResult(
                product_name=r["product_name"],
                answer=r["answer"],
                citations=r.get("citations", []),
                turns_used=r.get("turns_used", 0),
                error=r.get("error"),
                message_type=r.get("message_type", "text"),
                data=r.get("data"),
            )
            for r in final_state.get("agent_results", [])
        ]

        # Forward message_type and data from the primary (first successful) agent.
        primary = next((r for r in agent_results if r.error is None), None)
        message_type = primary.message_type if primary else "text"
        data = primary.data if primary else None

        response = ChatResponse(
            answer=final_state.get("final_answer", ""),
            sources_used=final_state.get("sources_used", []),
            session_id=session_id,
            routing_rationale=final_state.get("routing_rationale", ""),
            agent_results=agent_results,
            message_type=message_type,
            data=data,
        )

        logger.info(
            "chat complete | session=%s | sources=%s | answer=%d chars",
            session_id,
            response.sources_used,
            len(response.answer),
        )
        return response

    def health_check(self) -> Dict[str, bool]:
        """Return a health status dictionary for all system components.

        Returns:
            ``{"ollama": bool, "model": bool, "agents_ready": bool}``

            - ``ollama``: Ollama server is reachable.
            - ``model``:  The configured model is available in Ollama.
            - ``agents_ready``: At least one agent is initialised and ready.
        """
        from rag_system.exceptions import LLMConnectionError, LLMModelNotFoundError  # noqa: PLC0415

        ollama_up = getattr(self._llm, "is_running", lambda: False)()
        model_ok = False
        if ollama_up:
            try:
                getattr(self._llm, "ensure_model_available", lambda: None)()
                model_ok = True
            except (LLMConnectionError, LLMModelNotFoundError):
                model_ok = False

        agents_ready = bool(self._registry.ready_agents)

        status = {
            "ollama": ollama_up,
            "model": model_ok,
            "agents_ready": agents_ready,
        }
        logger.debug("Health check: %s", status)
        return status

    def list_products(self) -> List[Dict[str, str]]:
        """Return metadata for all registered product agents.

        Returns:
            List of dicts with ``product_name``, ``display_name``,
            ``description``, and ``is_ready`` keys.
        """
        return [
            {
                "product_name": a.product_name,
                "display_name": a.display_name,
                "description": a.description,
                "is_ready": str(a.is_ready),
            }
            for a in self._registry.agents.values()
        ]

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    def add_product(self, config: ProductConfig) -> None:
        """Register a new product agent and rebuild the graph.

        Args:
            config: ``ProductConfig`` for the new product.

        Raises:
            ValueError: If ``product_name`` is already registered.
            ``multi_agent.exceptions.ProductAgentInitError``: If document
                indexing fails.
        """
        from multi_agent.registry import _make_agent  # noqa: PLC0415

        agent = _make_agent(config, llm_client=self._llm)
        self._registry.register(agent)  # raises ValueError on duplicate
        agent.initialize()              # raises ProductAgentInitError on failure
        self._graph = build_graph(
            registry=self._registry,
            llm_client=self._llm,
            session_manager=self._session_manager,
        )
        logger.info("Added product '%s' and rebuilt graph.", config.product_name)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_product_configs(
        cls,
        product_configs: List[ProductConfig],
        *,
        llm_client: Optional[LLMClientProtocol] = None,
        session_manager: Optional[SessionManager] = None,
        auto_initialize: bool = True,
    ) -> "ChatSystem":
        """Create a fully configured ``ChatSystem`` from product configs.

        This is the recommended way to build a ``ChatSystem``.  It:
        1. Creates a ``ProductAgent`` for each config.
        2. Registers all agents in a new ``AgentRegistry``.
        3. Calls ``initialize_all()`` (triggers document indexing).
        4. Builds the LangGraph and returns the ready ``ChatSystem``.

        Args:
            product_configs:  List of ``ProductConfig`` instances.
            llm_client:       Optional shared LLM client (DI / testing).
            session_manager:  Optional session manager (DI / testing).
            auto_initialize:  If ``True`` (default), call ``initialize_all()``
                              before returning.  Set to ``False`` in tests to
                              avoid triggering real indexing.

        Returns:
            An initialised ``ChatSystem`` ready to handle queries.

        Raises:
            ``multi_agent.exceptions.GraphBuildError``: If no agents are
            successfully initialised and the graph cannot be built.
        """
        from multi_agent.llm import OllamaClient  # noqa: PLC0415

        shared_llm = llm_client or OllamaClient()
        registry = AgentRegistry.from_configs(product_configs, llm_client=shared_llm)

        if auto_initialize:
            init_results = registry.initialize_all()
            for name, exc in init_results.items():
                if exc is not None:
                    logger.error(
                        "Agent '%s' failed to initialise: %s", name, exc
                    )

        return cls(
            registry=registry,
            llm_client=shared_llm,
            session_manager=session_manager,
        )
