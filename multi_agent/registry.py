"""AgentRegistry — name-indexed lookup and lifecycle management for ProductAgents.

The registry is the single authoritative source of registered product agents.
It is created once at application startup (via ``ChatSystem.from_product_configs``
or manually) and passed into the LangGraph builder.

All LangGraph nodes receive the registry (not individual agents) so they can
look up agents by the routing slug at node execution time rather than at
graph-build time.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from multi_agent.exceptions import ProductAgentInitError, ProductAgentNotFoundError
from multi_agent.logger import get_logger
from multi_agent.models import ProductConfig
from multi_agent.product_agent import ProductAgent

logger = get_logger(__name__)

# Type alias covering both agent flavours.
AnyAgent = Any


def _make_agent(config: ProductConfig, *, llm_client=None) -> AnyAgent:
    """Return the appropriate agent instance for *config.agent_type*."""
    if config.agent_type == "payment_flow":
        from multi_agent.payment_flow_agent import PaymentFlowAgent  # noqa: PLC0415
        return PaymentFlowAgent(config, llm_client=llm_client)
    if config.agent_type == "driver_flow":
        from multi_agent.driver_flow_agent import DriverFlowAgent  # noqa: PLC0415
        return DriverFlowAgent(config, llm_client=llm_client)
    return ProductAgent(config, llm_client=llm_client)


class AgentRegistry:
    """Ordered mapping of product_name slug → ``ProductAgent``.

    Agents are registered with ``register()`` and looked up with ``get()``.
    ``initialize_all()`` must be called before the system processes any queries
    — it triggers document indexing for every registered agent.

    Thread-safety: ``register()`` and ``initialize_all()`` should be called
    during the single-threaded startup phase.  ``get()`` and ``agents`` are
    read-only and safe to call from multiple threads / LangGraph nodes.
    """

    def __init__(self) -> None:
        # Insertion-ordered dict (guaranteed in Python 3.7+).
        self._agents: Dict[str, AnyAgent] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, agent: AnyAgent) -> None:
        """Register *agent* under its ``product_name`` slug.

        Args:
            agent: A ``ProductAgent`` instance.

        Raises:
            ValueError: If an agent with the same ``product_name`` is already
                registered.  Duplicate registrations are an application
                configuration error.
        """
        name = agent.product_name
        if name in self._agents:
            raise ValueError(
                f"Agent '{name}' is already registered in the AgentRegistry. "
                "Each product_name must be unique."
            )
        self._agents[name] = agent
        logger.debug("Registered agent: '%s' (%s).", name, agent.display_name)

    @classmethod
    def from_configs(
        cls,
        configs: List[ProductConfig],
        *,
        llm_client=None,
    ) -> "AgentRegistry":
        """Factory: create and register agents from a list of ``ProductConfig``.

        Selects the agent class based on ``config.agent_type``:
        - ``"rag"`` (default) → ``ProductAgent``
        - ``"payment_flow"``  → ``PaymentFlowAgent``

        Args:
            configs:    List of product configurations.
            llm_client: Optional shared LLM client injected into RAG agents.

        Returns:
            A populated (but not yet initialised) ``AgentRegistry``.
        """
        registry = cls()
        for config in configs:
            agent = _make_agent(config, llm_client=llm_client)
            registry.register(agent)
        return registry

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize_all(self) -> Dict[str, Optional[Exception]]:
        """Call ``initialize()`` on every registered agent.

        Agents are initialised sequentially (indexing is CPU/network bound;
        parallelism would not help here without async I/O).

        Returns:
            ``{product_name: exception_or_None}`` mapping.
            ``None`` means success; an ``Exception`` means that agent's
            initialization failed.  The caller decides whether to raise or
            continue with a degraded registry.

        Note:
            An agent that fails to initialise is **not** removed from the
            registry.  Its ``is_ready`` property returns ``False``.  The
            routing LLM will still be informed of its existence but the
            graph's fallback logic will surface the error gracefully.
        """
        results: Dict[str, Optional[Exception]] = {}
        for name, agent in self._agents.items():
            logger.info("Initialising agent: '%s'...", name)
            try:
                agent.initialize()
                results[name] = None
                logger.info(
                    "Agent '%s' initialised (ready=%s, docs=%d).",
                    name,
                    agent.is_ready,
                    len(agent.doc_ids),
                )
            except Exception as exc:  # noqa: BLE001
                results[name] = exc
                logger.error(
                    "Agent '%s' initialisation failed: %s", name, exc, exc_info=True
                )
        return results

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, product_name: str) -> AnyAgent:
        """Return the agent registered under *product_name*.

        Args:
            product_name: The canonical slug (e.g. ``"olamoney"``).

        Raises:
            ProductAgentNotFoundError: If no agent with this name is registered.
        """
        if product_name not in self._agents:
            raise ProductAgentNotFoundError(
                f"No agent registered for product '{product_name}'. "
                f"Registered agents: {self.product_names}."
            )
        return self._agents[product_name]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def agents(self) -> Dict[str, AnyAgent]:
        """Read-only view of the ``{product_name: ProductAgent}`` mapping."""
        return dict(self._agents)

    @property
    def product_names(self) -> List[str]:
        """Ordered list of registered product name slugs."""
        return list(self._agents)

    @property
    def descriptions(self) -> Dict[str, str]:
        """``{product_name: description}`` mapping for use in routing prompts."""
        return {name: agent.description for name, agent in self._agents.items()}

    @property
    def ready_agents(self) -> Dict[str, AnyAgent]:
        """Agents where ``is_ready`` is ``True``."""
        return {name: a for name, a in self._agents.items() if a.is_ready}

    def __len__(self) -> int:
        return len(self._agents)

    def __contains__(self, product_name: str) -> bool:
        return product_name in self._agents
