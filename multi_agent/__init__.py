"""MultiAgentChatSystem — a production-grade multi-agent conversational system.

Public API
----------
The three exports below are all that most callers need:

    from multi_agent import ChatSystem, ProductConfig, ChatResponse

    system = ChatSystem.from_product_configs([
        ProductConfig(
            product_name="olamoney",
            display_name="OlaMoney",
            description="Ola Money wallet and credit services.",
            document_paths=[Path("products/olamoney/docs/faq.md")],
        ),
    ])

    response = system.chat(session_id="u1", query="What is OlaMoney?")
    print(response.answer)

Architecture
------------
- Orchestration:  LangGraph ``StateGraph``
- LLM backend:    Mistral via local Ollama
- Retrieval:      PageIndex (vectorless, tree-based RAG)
- Persistence:    JSON workspace + session files

See ``CLAUDE.md`` and the README for full documentation.
"""
from __future__ import annotations

from multi_agent.chat_system import ChatSystem
from multi_agent.models import AgentResult, ChatResponse, ConversationMessage, ProductConfig
from multi_agent.registry import AgentRegistry
from multi_agent.session import SessionManager

__version__: str = "0.1.0"
__all__ = [
    "ChatSystem",
    "ProductConfig",
    "ChatResponse",
    "AgentResult",
    "ConversationMessage",
    "AgentRegistry",
    "SessionManager",
]
