"""Pydantic request/response schemas for the MultiAgentChatSystem API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str
    query: str
    product_name: Optional[str] = None


class ChatResponseDTO(BaseModel):
    answer: str
    sources_used: List[str]
    routing_rationale: str
    message_type: str = "text"
    data: Optional[dict] = None


class ProductDTO(BaseModel):
    product_name: str
    display_name: str
    description: str
    is_ready: bool
