"""Prompt templates and LLM tool definitions for the MultiAgentChatSystem graph.

This module owns all prompt strings and routing tool schemas.  Keeping them
here (not in nodes.py) makes them easy to iterate on without touching node
logic.

Routing tool
------------
The orchestrate node uses Mistral's native tool-calling with
``ROUTING_TOOL_DEFINITION`` to force structured output.  When Mistral emits
a tool call for ``route_query``, the ``arguments`` dict is already parsed —
no fragile JSON extraction from free text.

Fallback parsing
----------------
If Mistral fails to emit a tool call (e.g. the model is not fine-tuned for
tool-calling), ``build_routing_messages`` formats the prompt to end with a
JSON snippet request so ``_parse_routing_content`` can extract ``target_agents``
from plain text.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from multi_agent.models import ConversationMessage

# ---------------------------------------------------------------------------
# Routing tool definition
# ---------------------------------------------------------------------------

ROUTING_TOOL_DEFINITION: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "route_query",
            "description": (
                "Decide which product agent(s) should handle the user's query. "
                "Return the product names that are relevant to the query. "
                "Return an empty list if no product is relevant."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_agents": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of product_name slugs to route to. "
                            "Use an empty list [] if the query is off-topic."
                        ),
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Brief explanation of the routing decision.",
                    },
                },
                "required": ["target_agents", "rationale"],
            },
        },
    }
]

# ---------------------------------------------------------------------------
# Routing prompt builder
# ---------------------------------------------------------------------------

_ROUTING_SYSTEM: str = """\
You are an intelligent query routing system for a multi-product customer support platform.

Your task: Decide which product agent(s) should handle the user's query.

Rules:
1. Read the user's query and the available products carefully.
2. Route to the most relevant product(s) — usually just one.
3. Route to multiple products ONLY if the query explicitly mentions or compares multiple products.
4. If the query is off-topic or no product is relevant, return an empty target_agents list.
5. Use ONLY the exact product_name slugs provided — do not invent names.
6. Always call the route_query tool with your decision.
"""


def build_routing_messages(
    query: str,
    descriptions: Dict[str, str],
    history: List[ConversationMessage],
    max_history_turns: int = 3,
) -> List[dict]:
    """Construct the message list for the routing LLM call.

    Args:
        query:             The current user question.
        descriptions:      ``{product_name: description}`` from the registry.
        history:           Recent conversation history for context.
        max_history_turns: How many recent messages to include (default 3).

    Returns:
        OpenAI-compatible message list ready for ``OllamaClient.chat()``.
    """
    product_lines = "\n".join(
        f"  - {name}: {desc}" for name, desc in descriptions.items()
    )
    products_block = f"Available products:\n{product_lines}"

    # Build a brief conversation context block.
    recent = history[-max_history_turns:] if history else []
    if recent:
        ctx_lines = []
        for msg in recent:
            label = "User" if msg.role == "user" else "Assistant"
            ctx_lines.append(f"{label}: {msg.content}")
        context_block = "Recent conversation:\n" + "\n".join(ctx_lines) + "\n\n"
    else:
        context_block = ""

    user_content = (
        f"{context_block}"
        f"{products_block}\n\n"
        f"User query: {query}\n\n"
        "Call route_query with your decision."
    )

    return [
        {"role": "system", "content": _ROUTING_SYSTEM},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Aggregation prompt builder
# ---------------------------------------------------------------------------

_AGGREGATION_SYSTEM: str = """\
You are a helpful assistant synthesizing answers from multiple product support agents.

Your task:
- Combine the provided agent answers into a single, coherent, and concise response.
- Do not attribute information to specific agents or products unless the user asked for a comparison.
- If the user asked to compare products, present information clearly for each product.
- Preserve accuracy — do not add information not present in the answers.
- End your response with: "Let me know if you need anything else!"
"""


def build_aggregation_messages(
    query: str,
    agent_answers: List[Dict[str, str]],
) -> List[dict]:
    """Construct the message list for the aggregation LLM call.

    Args:
        query:         The original user question.
        agent_answers: List of dicts with ``product_name`` and ``answer`` keys.

    Returns:
        OpenAI-compatible message list ready for ``ChatOllamaClient.complete()``.
    """
    answers_block = "\n\n".join(
        f"[{item['product_name']}]\n{item['answer']}"
        for item in agent_answers
    )

    user_content = (
        f"Original question: {query}\n\n"
        f"Answers from agents:\n{answers_block}\n\n"
        "Please synthesize these into a single, coherent response."
    )

    return [
        {"role": "system", "content": _AGGREGATION_SYSTEM},
        {"role": "user", "content": user_content},
    ]
