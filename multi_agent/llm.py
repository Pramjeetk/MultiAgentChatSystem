"""LLM client for MultiAgentChatSystem.

Imports ``OllamaClient`` directly from ``rag_system.llm`` — no duplication.
Adds a thin ``ChatOllamaClient`` subclass that exposes a ``complete()``
convenience method for prompt-response interactions that don't need tool-calling
(e.g. routing decisions, multi-agent answer aggregation).

Usage
-----
    # For nodes that need tool-calling (routing with structured output):
    from multi_agent.llm import OllamaClient
    client = OllamaClient()
    response = client.chat(messages, tools=[ROUTING_TOOL])

    # For nodes that need plain text responses (aggregation, fallback synthesis):
    from multi_agent.llm import ChatOllamaClient
    client = ChatOllamaClient()
    text = client.complete(messages)

Model swapping
--------------
Change ``ollama_model`` in ``config.yaml`` or set the ``OLLAMA_MODEL``
environment variable.  Both ``OllamaClient`` and ``ChatOllamaClient`` read
from ``settings.ollama_model`` at construction.
"""
from __future__ import annotations

from typing import List, Optional

# Re-export unchanged — callers that need the base class import it from here.
from rag_system.llm import OllamaClient  # noqa: F401

from multi_agent.logger import get_logger

logger = get_logger(__name__)


class ChatOllamaClient(OllamaClient):
    """``OllamaClient`` variant with a ``complete()`` convenience method.

    ``complete()`` sends messages and returns the response text directly,
    without tool definitions.  This is used by the ``orchestrate`` node (for
    the JSON-fallback path) and the ``aggregate`` node (synthesis prompt).

    Inherits all retry, timeout, and health-check behaviour from
    ``OllamaClient``.

    Args:
        base_url: Override the Ollama server URL.
        model: Override the model tag.
        timeout: Override the request timeout in seconds.
    """

    def complete(self, messages: List[dict], *, system: Optional[str] = None) -> str:
        """Send a chat request and return the text response content.

        No tool definitions are passed — this is a plain conversation turn.

        Args:
            messages: OpenAI-compatible message list.
            system:   Optional system prompt prepended as the first message.
                      If provided, it is prepended only if the messages list
                      does not already start with a ``"system"`` role message.

        Returns:
            The text content of the model response.  Empty string if the
            model returns no content.
        """
        full_messages = list(messages)
        if system and (not full_messages or full_messages[0].get("role") != "system"):
            full_messages = [{"role": "system", "content": system}] + full_messages

        logger.debug(
            "ChatOllamaClient.complete (model=%s, messages=%d)",
            self.model,
            len(full_messages),
        )
        response = self.chat(messages=full_messages, tools=None)
        return response.message.content or ""
