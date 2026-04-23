"""FastAPI server for MultiAgentChatSystem.

Routes
------
GET  /products          List all registered product agents.
POST /products          Upload a markdown file and register a new product agent.
POST /chat              Send a query; returns the multi-agent answer.
GET  /health            System health check (Ollama + model + agents).

Run with:
    uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import ChatRequest, ChatResponseDTO, ProductDTO
from multi_agent.chat_system import ChatSystem
from multi_agent.exceptions import ProductAgentInitError
from multi_agent.logger import get_logger
from multi_agent.models import ProductConfig

logger = get_logger(__name__)

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_BASE_DIR = Path(__file__).parent.parent  # repo root


def _discover_product_configs() -> List[ProductConfig]:
    """Scan products/*/docs/*.md and build ProductConfig list.

    If a product directory contains a ``product.yaml`` file, its
    ``display_name`` and ``description`` fields override the auto-derived values.

    product.yaml format:
        display_name: "My Product Name"
        description:  "One-sentence description."
    """
    import yaml  # noqa: PLC0415

    configs: List[ProductConfig] = []
    products_dir = _BASE_DIR / "products"
    if not products_dir.exists():
        return configs

    for product_dir in sorted(products_dir.iterdir()):
        if not product_dir.is_dir():
            continue

        name = product_dir.name

        # Load optional metadata sidecar.
        meta: dict = {}
        meta_file = product_dir / "product.yaml"
        if meta_file.exists():
            try:
                with meta_file.open("r", encoding="utf-8") as fh:
                    meta = yaml.safe_load(fh) or {}
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read %s: %s", meta_file, exc)

        display_name = meta.get("display_name") or name.replace("_", " ").replace("-", " ").title()
        description = meta.get("description") or f"{display_name} product documentation and FAQ."
        agent_type = meta.get("agent_type") or "rag"

        # RAG agents require at least one markdown document.
        docs_dir = product_dir / "docs"
        md_files = sorted(docs_dir.glob("*.md")) if docs_dir.exists() else []
        if agent_type == "rag" and not md_files:
            logger.warning("Skipping '%s': no docs found and agent_type is 'rag'.", name)
            continue

        configs.append(
            ProductConfig(
                product_name=name,
                display_name=display_name,
                description=description,
                document_paths=md_files,
                workspace_dir=_BASE_DIR / "workspace" / name,
                agent_type=agent_type,
            )
        )
        logger.info("Discovered product: '%s' (agent_type=%s, docs=%d)", name, agent_type, len(md_files))

    return configs


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Boot ChatSystem on startup; store in app.state."""
    logger.info("API server starting up — loading ChatSystem...")
    configs = _discover_product_configs()
    chat_system = ChatSystem.from_product_configs(configs, auto_initialize=True)
    app.state.chat_system = chat_system
    logger.info("ChatSystem ready with %d product(s).", len(configs))
    yield
    logger.info("API server shutting down.")


app = FastAPI(title="MultiAgentChatSystem API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080", "http://127.0.0.1:8080"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/products", response_model=List[ProductDTO])
def list_products(request: Request) -> List[ProductDTO]:
    """Return all registered product agents."""
    chat_system: ChatSystem = request.app.state.chat_system
    raw = chat_system.list_products()
    return [
        ProductDTO(
            product_name=p["product_name"],
            display_name=p["display_name"],
            description=p["description"],
            is_ready=p["is_ready"] == "True" or p["is_ready"] is True,
        )
        for p in raw
    ]


@app.post("/chat", response_model=ChatResponseDTO)
def chat(request: Request, body: ChatRequest) -> ChatResponseDTO:
    """Send a query and return the multi-agent answer."""
    chat_system: ChatSystem = request.app.state.chat_system
    try:
        response = chat_system.chat(
            session_id=body.session_id,
            query=body.query,
            product_name=body.product_name,
        )
    except Exception as exc:
        logger.error("Chat error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponseDTO(
        answer=response.answer,
        sources_used=response.sources_used,
        routing_rationale=response.routing_rationale,
        message_type=response.message_type,
        data=response.data,
    )


@app.post("/products", response_model=ProductDTO, status_code=201)
async def add_product(
    request: Request,
    title: str = Form(...),
    product_id: str = Form(...),
    description: str = Form(...),
    file: UploadFile = File(...),
) -> ProductDTO:
    """Upload a markdown file and register a new product agent.

    Args:
        title:       Display name for the product (e.g. "My Finance App").
        product_id:  URL-safe slug (e.g. "myfinanceapp"). Must match ^[a-z0-9][a-z0-9_-]*$.
        description: One-sentence description used in routing prompts.
        file:        Markdown (.md) file containing product documentation.
    """
    if not _SLUG_RE.match(product_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "product_id must be lowercase alphanumeric with optional hyphens/underscores "
                "and must start with a letter or digit."
            ),
        )

    if not file.filename or not file.filename.endswith(".md"):
        raise HTTPException(status_code=422, detail="Only .md files are accepted.")

    # Persist the uploaded file.
    docs_dir = _BASE_DIR / "products" / product_id / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    dest = docs_dir / f"{product_id}.md"
    content = await file.read()
    dest.write_bytes(content)
    logger.info("Saved uploaded doc to %s (%d bytes).", dest, len(content))

    config = ProductConfig(
        product_name=product_id,
        display_name=title,
        description=description,
        document_paths=[dest],
        workspace_dir=_BASE_DIR / "workspace" / product_id,
    )

    chat_system: ChatSystem = request.app.state.chat_system
    try:
        chat_system.add_product(config)
    except ValueError as exc:
        # Duplicate product_id
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ProductAgentInitError as exc:
        logger.error("Failed to initialise product '%s': %s", product_id, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ProductDTO(
        product_name=product_id,
        display_name=title,
        description=description,
        is_ready=True,
    )


@app.get("/health")
def health(request: Request) -> dict:
    """Return system health status."""
    chat_system: ChatSystem = request.app.state.chat_system
    return chat_system.health_check()
