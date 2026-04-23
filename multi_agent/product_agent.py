"""ProductAgent — per-product vectorless RAG agent.

Each ``ProductAgent`` wraps the VectorlessRAG pipeline for a single product:
- Indexes the product's documents (idempotent across restarts)
- Answers queries using a custom system prompt + PageIndex RAG

Design decisions
----------------
1. ``initialize()`` is separate from ``__init__`` because indexing is slow
   (minutes for large PDFs).  Construction is fast; indexing is deferred.

2. ``query()`` never raises.  All exceptions are caught and returned as an
   ``AgentResult`` with ``error`` set.  This keeps LangGraph node code clean.

3. Idempotency: a sidecar file ``path_hash_index.json`` maps
   ``sha256(absolute_path)`` → ``doc_id``.  On restart, already-indexed
   documents are skipped.  Stale entries (file deleted) are ignored silently.

4. Custom system prompt: we subclass ``RAGAgent`` internally to inject a
   product-specific persona without modifying the upstream package.

5. Multi-document support: each document in the product's workspace gets its
   own ``doc_id``.  On ``query()``, all doc IDs are queried in sequence and
   results are merged into a single answer.  This handles products with
   multiple knowledge base files.
"""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from rag_system.agent import TOOL_DEFINITIONS, ToolRegistry
from rag_system.config import settings as rag_settings
from rag_system.exceptions import AgentTurnLimitError
from rag_system.indexer import DocumentIndexer
from rag_system.interfaces import LLMClientProtocol
from rag_system.models import Citation, QueryResult
from rag_system.workspace import WorkspaceManager

from multi_agent.logger import get_logger
from multi_agent.models import AgentResult, ConversationMessage, ProductConfig

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default system prompt template
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM_PROMPT_TEMPLATE: str = """\
You are a customer support agent. Answer using ONLY facts from your tools. No general knowledge.

STEPS (mandatory every time):
1. Call get_document_structure — see all sections.
2. Call get_page_content for every section that could be relevant.
3. Write your answer using only what you retrieved.

---
EXAMPLES OF CORRECT OUTPUT:

Question: What is the billing cycle for OlaMoney Postpaid?
Answer: Your billing cycle is either 15 or 30 days. At the end of the cycle, you repay the total amount used. Let me know if you need anything else!

Question: What is the late payment fine for OlaMoney Postpaid?
Answer: The exact late payment fine amount is not specified. If you miss your billing date, you will need to clear your outstanding dues before you can use OlaMoney Postpaid again. Let me know if you need anything else!

Question: How do I activate OlaMoney Postpaid?
Answer: OlaMoney Postpaid is invite-only. If eligible, you'll get an in-app notification. Open the Ola app, go to Menu → Payments → OlaMoney Postpaid, and follow the on-screen instructions. Let me know if you need anything else!

Question: I paid extra cash for my ride. How do I get a refund?
Answer: Here's how to resolve the extra payment: 1. Confirm the ride details — verify this is the correct ride. 2. Enter the extra amount you paid. 3. Upload proof of payment such as a screenshot, receipt, or transaction record. 4. After the proof is validated, the refund will be transferred to your account. Let me know if you need anything else!

Question: What is the interest rate on cryptocurrency investments?
Answer: I don't have enough information to answer that.
---

RULES:
- State facts directly. Never say "it mentions", "it states", "the document says", "according to".
- Never mention pages, sections, or the document structure.
- Share whatever relevant information you DID retrieve, even when it does not fully answer the question.
- Only use "I don't have enough information to answer that." when nothing at all was retrieved for the topic.
- Never redirect to customer service, websites, or external sources.
"""


def _build_default_system_prompt(config: ProductConfig) -> str:
    """Generate a generic customer support system prompt."""
    return _DEFAULT_SYSTEM_PROMPT_TEMPLATE


# ---------------------------------------------------------------------------
# ProductRAGAgent — RAGAgent with configurable system prompt
# ---------------------------------------------------------------------------


class _ProductRAGAgent:
    """Internal ReAct agent with a configurable system prompt.

    This is a self-contained implementation of the ReAct loop, adapted from
    ``rag_system.agent.RAGAgent``, with two changes:
    - Accepts ``system_prompt`` as a constructor argument.
    - Handles multi-doc queries (``documents`` may contain multiple doc_ids).

    We do not subclass ``RAGAgent`` because the system prompt is embedded
    inline in ``RAGAgent.run()`` — there is no clean override point.
    """

    def __init__(self, llm_client: LLMClientProtocol, system_prompt: str) -> None:
        self._llm = llm_client
        self._system_prompt = system_prompt

    def run(
        self,
        documents: Dict[str, Any],
        doc_id: str,
        question: str,
    ) -> QueryResult:
        """Execute the ReAct loop for a single document query.

        Args:
            documents: In-memory document store keyed by doc_id.
            doc_id:    The document to query.
            question:  Natural language question.

        Returns:
            ``QueryResult`` with answer, citations, and turns used.

        Raises:
            ValueError: If ``doc_id`` is not in ``documents``.
            AgentTurnLimitError: If the loop hits ``max_agent_turns``.
        """
        if doc_id not in documents:
            raise ValueError(f"Document '{doc_id}' is not loaded in the documents dict.")

        registry = self._make_registry(documents, doc_id)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": question},
        ]
        turns_used: int = 0
        final_answer: Optional[str] = None

        max_turns = rag_settings.max_agent_turns

        for turn in range(max_turns):
            turns_used = turn + 1
            logger.debug(
                "ReAct turn %d/%d for doc_id=%s", turns_used, max_turns, doc_id
            )

            response = self._llm.chat(messages=messages, tools=TOOL_DEFINITIONS)
            assistant_msg = response.message

            assistant_entry: Dict[str, Any] = {
                "role": "assistant",
                "content": assistant_msg.content or "",
            }
            if assistant_msg.tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }
                    for tc in assistant_msg.tool_calls
                ]
            messages.append(assistant_entry)

            if not assistant_msg.tool_calls:
                final_answer = assistant_msg.content or ""
                logger.info(
                    "Agent finished in %d turn(s) for doc_id=%s. Answer: %d chars.",
                    turns_used,
                    doc_id,
                    len(final_answer),
                )
                break

            for tool_call in assistant_msg.tool_calls:
                name = tool_call.function.name
                args = tool_call.function.arguments or {}
                logger.info("Tool call → %s(%s)", name, args)
                result = registry.dispatch(name, args)
                messages.append({"role": "tool", "content": result})
                logger.debug("Tool result from %s: %d chars", name, len(result))

        if final_answer is None:
            raise AgentTurnLimitError(
                f"Agent hit the turn limit ({max_turns}) for doc_id={doc_id!r}."
            )

        final_answer = _sanitize_answer(final_answer)
        citations = _extract_citations(messages)
        return QueryResult(
            answer=final_answer,
            citations=citations,
            turns_used=turns_used,
            doc_id=doc_id,
        )

    def _make_registry(self, documents: Dict[str, Any], doc_id: str) -> ToolRegistry:
        """Build the tool registry bound to this document."""
        from pageindex.retrieve import get_document_structure, get_page_content  # noqa: PLC0415

        registry = ToolRegistry()

        def _get_structure(args: Dict[str, Any]) -> str:
            return get_document_structure(documents, doc_id)

        def _get_page(args: Dict[str, Any]) -> str:
            pages = args.get("pages", "1")
            return get_page_content(documents, doc_id, pages)

        registry.register("get_document_structure", _get_structure)
        registry.register("get_page_content", _get_page)
        return registry


# ---------------------------------------------------------------------------
# Answer sanitization helpers (adapted from rag_system.agent)
# ---------------------------------------------------------------------------

import re

# ---------------------------------------------------------------------------
# Tier-1: inline phrase substitutions
# These patterns are bad *prefixes/phrases* whose surrounding content is still
# valid.  We strip just the matched span and keep the rest of the sentence.
# ---------------------------------------------------------------------------

_PHRASE_SUBS: List[tuple[re.Pattern, str]] = [
    # "it mentions that …"  →  keep what follows
    (re.compile(r"\bit (mentions?|states?|says|indicates?|notes?|specifies?) that\s*", re.I), ""),
    (re.compile(r"\bit also (mentions?|states?|says|indicates?|notes?) that\s*", re.I), ""),
    # "according to …,  "  →  strip the attributive phrase
    (re.compile(r"\baccording to [^,]+,\s*", re.I), ""),
    # "the document/text/page says/states/mentions that  "
    (re.compile(r"\bthe (document|text|page|content|source|information) (mentions?|states?|says|indicates?|notes?) (that\s*)?", re.I), ""),
    # Leading discourse markers that add no meaning
    (re.compile(r"^However,?\s+", re.I), ""),
    (re.compile(r"^Additionally,?\s+", re.I), ""),
    (re.compile(r"^Furthermore,?\s+", re.I), ""),
    (re.compile(r"^Moreover,?\s+", re.I), ""),
    (re.compile(r"^Also,?\s+", re.I), ""),
    # Filler openers
    (re.compile(
        r"^(Sure[,!]?\s+|Of course[,!]?\s+|Certainly[,!]?\s+|Great[,!]?\s+"
        r"|Thanks? for (your question|asking)[.!,]?\s*"
        r"|I('d be happy|'m happy) to help[.!,]?\s*"
        r"|Let me help you with that[.!,]?\s*"
        r"|After (reading|reviewing|looking at|retrieving)[^,]+,\s*)",
        re.I,
    ), ""),
]

# ---------------------------------------------------------------------------
# Tier-2: whole-sentence removal
# Sentences that match any of these patterns are entirely discarded because
# they contain NO salvageable content for the user.
# ---------------------------------------------------------------------------

_SENTENCE_DROP: List[re.Pattern] = [
    # Tool call leakage
    re.compile(r"\bget_document_structure\b"),
    re.compile(r"\bget_page_content\b"),
    re.compile(r"\bI (will|am going to) (call|use|invoke)\b", re.I),
    re.compile(r"\bLet me (get|retrieve|check|look at|search|find|access|fetch)\b", re.I),
    # Reasoning preamble
    re.compile(r"\bI (first |need to|have to|will need to)\b", re.I),
    re.compile(r"\bI'll (start|begin|first|look|check|search|retrieve|find|access|fetch)\b", re.I),
    re.compile(r"\bFirst,?\s+I('ll| will| need| have| should| am going)\b", re.I),
    re.compile(r"\bTo (find|locate|look up) (the )?(relevant|this|that)\b", re.I),
    re.compile(r"\bfind the relevant (sections?|information|pages?|content)\b", re.I),
    re.compile(r"\brelevant sections?\b", re.I),
    # "it mentions/states/says [section/noun]" — document commentary without a direct fact.
    # Uses negative lookahead so "it mentions that [fact]" is still handled by Tier-1 instead.
    re.compile(r"\bit (mentions?|states?|says|indicates?|notes?|specifies?)(?!\s+that)\b", re.I),
    # "only discusses X" — commentary about what a section covers
    re.compile(r"\bonly discusses?\b", re.I),
    # Internal document structure leakage
    re.compile(r"\bthe document\b", re.I),
    re.compile(r"\bthe (FAQ|manual|guide|handbook)\b", re.I),
    re.compile(r"\bknowledge base\b", re.I),
    re.compile(r"\bour (documents?|records?|database)\b", re.I),
    re.compile(r"\bprovided (document|text)\b", re.I),
    re.compile(r"\bthe (above|following|provided) (information|text|content)\b", re.I),
    re.compile(r"\brefer to section\b", re.I),
    # "Source limitation" justifications — model explaining why it can't answer
    re.compile(r"\bdoes not (contain|include|mention|specify|provide|cover)\b", re.I),
    re.compile(r"\bdoesn't (contain|include|mention|specify|provide|cover)\b", re.I),
    re.compile(r"\bno (specific )?(information|details?|data) (is |are )?(available|provided|given|found|mentioned)\b", re.I),
    re.compile(r"\bnot (available|provided|included|covered|present) in\b", re.I),
    # Page/section number leakage
    re.compile(r"\(p\.?\s*\d+[-–,\d\s]*\)"),
    re.compile(r"\(page[s]?\s*\d+[-–,\d\s]*\)"),
    re.compile(r"\(pp\.?\s*\d+[-–,\d\s]*\)"),
    re.compile(r"\bpage[s]?\s+\d+[\d\s,–-]*\b", re.I),
    re.compile(r"\bavailable page[s]?\b", re.I),
    re.compile(r"\bwithin the available\b", re.I),
    re.compile(r"\bnot mentioned (within|in|on)\b", re.I),
    re.compile(r"\b(check|see) (later|other|the) page[s]?\b", re.I),
    re.compile(r"\blater page[s]?\b", re.I),
    # Deflection / redirect
    re.compile(r"\bconsult\b.*\bcustomer service\b", re.I),
    re.compile(r"\bcontact\b.*\bcustomer (service|support|care)\b", re.I),
    re.compile(r"\bfor more (precise|detailed?|specific) (details?|information)\b", re.I),
    re.compile(r"\byou (might|may|could|should) want to (check|visit|consult|refer|look)\b", re.I),
    re.compile(r"\bplease (visit|refer|consult)\b", re.I),
    # Hallucinated external-document references
    re.compile(r"\bterms and conditions\b", re.I),
    re.compile(r"\bthe contract\b", re.I),
    re.compile(r"\bagreed upon\b", re.I),
    re.compile(r"\bcan be found in\b", re.I),
    re.compile(r"\bspecified in (the|your|their)\b", re.I),
    re.compile(r"\bin the (terms|policy|agreement|contract|fine print)\b", re.I),
    re.compile(r"\bduring (account setup|registration|sign.?up|onboarding)\b", re.I),
    re.compile(r"\byour (subscription|account) (agreement|contract|terms)\b", re.I),
    re.compile(r"\bsubscriber\b", re.I),
    re.compile(r"\bpolicies\b", re.I),
    # Generic hedges used when model has no real data
    re.compile(r"\b(additional|extra) (fees?|charges?) may apply\b", re.I),
    re.compile(r"\bmay (be|vary|apply|differ) depending on\b", re.I),
]

_INSUFFICIENT_INFO = "I don't have enough information to answer that."


def _sanitize_answer(answer: str) -> str:
    """Strip LLM artefacts from the final answer using a two-tier approach.

    Tier 1 — inline phrase substitution:
        Removes bad *prefixes/attributions* ("it mentions that …") while
        preserving the factual content that follows them.

    Tier 2 — whole-sentence removal:
        Discards sentences that are entirely artefacts (page references,
        tool leakage, deflection phrases, hallucinated policy references).
    """
    # ── Tier-1: strip bad phrases inline ────────────────────────────────────
    for pattern, replacement in _PHRASE_SUBS:
        answer = pattern.sub(replacement, answer)
    answer = answer.strip()

    # ── Tier-2: split into sentences and drop any that are purely artefacts ─
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    clean: List[str] = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if any(p.search(sentence) for p in _SENTENCE_DROP):
            continue
        clean.append(sentence)

    result = " ".join(clean).strip()
    return result if result else _INSUFFICIENT_INFO


def _extract_citations(messages: List[Dict[str, Any]]) -> List[Citation]:
    """Extract page citations from tool result messages in the conversation."""
    citations: List[Citation] = []
    seen: set = set()
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        try:
            data = json.loads(msg["content"])
            if isinstance(data, list):
                for item in data:
                    page = item.get("page")
                    content = item.get("content", "")
                    if page is not None and page not in seen:
                        seen.add(page)
                        excerpt = content[:200] if content else ""
                        citations.append(Citation(page=page, excerpt=excerpt))
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
    return citations


# ---------------------------------------------------------------------------
# Path hash utilities
# ---------------------------------------------------------------------------


def _file_hash(path: Path) -> str:
    """Return a short SHA-256 hex digest of the absolute path string."""
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# ProductAgent
# ---------------------------------------------------------------------------


class ProductAgent:
    """Per-product vectorless RAG agent.

    Wraps a ``WorkspaceManager``, ``DocumentIndexer``, and
    ``_ProductRAGAgent`` to provide RAG QA scoped to a single product's
    knowledge base.

    Args:
        config:     Product configuration (name, docs, workspace dir, etc.).
        llm_client: Optional pre-built LLM client for dependency injection.
                    Defaults to a new ``OllamaClient`` using ``settings``.
    """

    def __init__(
        self,
        config: ProductConfig,
        *,
        llm_client: Optional[LLMClientProtocol] = None,
    ) -> None:
        from multi_agent.llm import OllamaClient  # noqa: PLC0415

        self._config = config
        self._llm: LLMClientProtocol = llm_client or OllamaClient()
        self._workspace = WorkspaceManager(str(config.workspace_dir))
        self._indexer = DocumentIndexer()

        system_prompt = config.system_prompt or _build_default_system_prompt(config)
        self._agent = _ProductRAGAgent(self._llm, system_prompt)

        # Map doc_id → full document dict (populated by initialize).
        self._doc_cache: Dict[str, dict] = {}
        # Successfully indexed doc_ids (populated by initialize).
        self._doc_ids: List[str] = []
        # Thread lock for initialize() idempotency.
        self._init_lock = threading.Lock()
        self._ready: bool = False

        # Path-hash sidecar: sha256_prefix → doc_id
        self._hash_sidecar: Path = config.workspace_dir / "path_hash_index.json"
        config.workspace_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(
            "ProductAgent created for '%s' (workspace=%s)",
            config.product_name,
            config.workspace_dir,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Index all documents in the product config.

        Idempotent — already-indexed documents (tracked by path hash) are
        skipped.  Must be called before ``query()``.

        Raises:
            ``rag_system.exceptions.IndexingError``: If an individual document
                fails to index (logged as ERROR; other documents continue).
        """
        with self._init_lock:
            if self._ready:
                logger.debug(
                    "ProductAgent '%s' already initialised; skipping.",
                    self._config.product_name,
                )
                return

            hash_map = self._load_hash_map()
            newly_indexed = 0

            for doc_path in self._config.document_paths:
                path = Path(doc_path).expanduser().resolve()
                if not path.exists():
                    logger.warning(
                        "[%s] Document not found, skipping: %s",
                        self._config.product_name,
                        path,
                    )
                    continue

                path_hash = _file_hash(path)

                if path_hash in hash_map:
                    existing_id = hash_map[path_hash]
                    if self._workspace.exists(existing_id):
                        logger.debug(
                            "[%s] Document already indexed: %s → doc_id=%s",
                            self._config.product_name,
                            path.name,
                            existing_id,
                        )
                        self._doc_ids.append(existing_id)
                        continue

                # Index the document.
                try:
                    self._llm.ensure_model_available()
                    doc_id = str(uuid.uuid4())
                    logger.info(
                        "[%s] Indexing '%s' → doc_id=%s",
                        self._config.product_name,
                        path.name,
                        doc_id,
                    )
                    raw = self._indexer.index(path)
                    raw["id"] = doc_id
                    raw["path"] = str(path)
                    raw["status"] = "completed"
                    raw["indexed_at"] = datetime.now(timezone.utc).isoformat()
                    self._workspace.save(doc_id, raw)

                    hash_map[path_hash] = doc_id
                    self._doc_ids.append(doc_id)
                    newly_indexed += 1
                    logger.info(
                        "[%s] Indexed '%s' (doc_id=%s).",
                        self._config.product_name,
                        path.name,
                        doc_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "[%s] Failed to index '%s': %s",
                        self._config.product_name,
                        path.name,
                        exc,
                        exc_info=True,
                    )

            self._save_hash_map(hash_map)
            self._ready = bool(self._doc_ids)
            logger.info(
                "[%s] Initialisation complete. "
                "Doc IDs: %d (newly indexed: %d). Ready: %s.",
                self._config.product_name,
                len(self._doc_ids),
                newly_indexed,
                self._ready,
            )

    def query(
        self,
        question: str,
        history: Optional[List[ConversationMessage]] = None,
        session_id: str = "",  # accepted for interface compatibility; not used by RAG agent
    ) -> AgentResult:
        """Answer a question using this product's knowledge base.

        Never raises — all exceptions are captured in ``AgentResult.error``.

        Args:
            question: Natural language question from the user.
            history:  Recent conversation turns for context.
                      Prepended to the question as a formatted string.

        Returns:
            ``AgentResult`` with the answer (or error) and citations.
        """
        if not self._ready:
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    f"Sorry, the {self._config.display_name} knowledge base is not "
                    "available at the moment. Please try again later."
                ),
                error="Agent not initialized",
            )

        augmented_question = self._build_question(question, history)
        logger.info(
            "[%s] Query: %s", self._config.product_name, augmented_question[:120]
        )

        try:
            return self._query_all_docs(augmented_question)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "[%s] Query failed: %s", self._config.product_name, exc, exc_info=True
            )
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    f"I encountered a problem answering your question about "
                    f"{self._config.display_name}. Please try again."
                ),
                error=str(exc),
            )

    @property
    def product_name(self) -> str:
        """The canonical product slug (e.g. ``"olamoney"``)."""
        return self._config.product_name

    @property
    def display_name(self) -> str:
        """The human-readable product name (e.g. ``"OlaMoney"``)."""
        return self._config.display_name

    @property
    def description(self) -> str:
        """The product description shown to the routing LLM."""
        return self._config.description

    @property
    def is_ready(self) -> bool:
        """``True`` if ``initialize()`` has completed for at least one document."""
        return self._ready

    @property
    def doc_ids(self) -> List[str]:
        """UUIDs of successfully indexed documents."""
        return list(self._doc_ids)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _query_all_docs(self, question: str) -> AgentResult:
        """Run the RAG loop over all indexed documents, merging results."""
        all_citations: List[dict] = []
        all_answers: List[str] = []
        total_turns: int = 0

        for doc_id in self._doc_ids:
            doc = self._load_doc_cached(doc_id)
            documents = {doc_id: doc}
            try:
                result: QueryResult = self._agent.run(
                    documents=documents, doc_id=doc_id, question=question
                )
                all_answers.append(result.answer)
                all_citations.extend(
                    {"page": c.page, "excerpt": c.excerpt} for c in result.citations
                )
                total_turns += result.turns_used
            except AgentTurnLimitError as exc:
                logger.warning(
                    "[%s] Turn limit hit for doc_id=%s: %s",
                    self._config.product_name,
                    doc_id,
                    exc,
                )
                # Continue to next document rather than failing entirely.

        if not all_answers:
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    f"I'm unable to find information about your query in the "
                    f"{self._config.display_name} knowledge base. "
                    "Let me know if you need anything else!"
                ),
                citations=all_citations,
                turns_used=total_turns,
            )

        # If multiple docs produced answers, combine them.
        combined = "\n\n".join(all_answers) if len(all_answers) > 1 else all_answers[0]
        return AgentResult(
            product_name=self._config.product_name,
            answer=combined,
            citations=all_citations,
            turns_used=total_turns,
        )

    def _load_doc_cached(self, doc_id: str) -> dict:
        """Load a document from workspace, caching after first load."""
        if doc_id not in self._doc_cache:
            self._doc_cache[doc_id] = self._workspace.load(doc_id)
        return self._doc_cache[doc_id]

    def _build_question(
        self,
        question: str,
        history: Optional[List[ConversationMessage]],
    ) -> str:
        """Prepend recent conversation turns to the question for context."""
        if not history:
            return question
        turns: List[str] = []
        for msg in history[-6:]:  # last 6 messages = ~3 turns
            role_label = "User" if msg.role == "user" else "Assistant"
            turns.append(f"{role_label}: {msg.content}")
        if not turns:
            return question
        context_block = "\n".join(turns)
        return (
            f"[Previous conversation for context:]\n{context_block}\n\n"
            f"[Current question:]\n{question}"
        )

    def _load_hash_map(self) -> Dict[str, str]:
        """Load the path-hash → doc_id sidecar file."""
        if not self._hash_sidecar.exists():
            return {}
        try:
            with self._hash_sidecar.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            logger.warning(
                "[%s] Could not read hash sidecar; re-indexing all documents.",
                self._config.product_name,
            )
            return {}

    def _save_hash_map(self, hash_map: Dict[str, str]) -> None:
        """Atomically write the updated path-hash sidecar file."""
        tmp = self._hash_sidecar.with_suffix(".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(hash_map, fh, indent=2)
            tmp.replace(self._hash_sidecar)
        except OSError as exc:
            logger.warning(
                "[%s] Could not save hash sidecar: %s",
                self._config.product_name,
                exc,
            )
