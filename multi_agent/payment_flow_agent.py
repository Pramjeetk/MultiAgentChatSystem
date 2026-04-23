"""PaymentFlowAgent — stateful multi-step conversation flow for payment issues.

Architecture
------------
The agent runs a two-level state machine:

Level 1 — sub-topic routing (INIT step):
    The user's first message is matched against keyword sets defined in
    ``_SUB_TOPIC_ROUTING``.  Each entry mirrors an ISSUE_TYPE section in
    ``payment_related.md``.  When a match is found the sub_topic is stored in
    session state and the appropriate Level-2 flow begins.

    If no keyword matches, the agent presents a clarification menu.

Level 2 — per-sub-topic flow:
    Each sub-topic defines its own sequence of steps.  All flows share the
    same ride-selection step (AWAIT_SELECTION) but diverge after that.

    extra_payment  : AWAIT_SELECTION → AWAIT_PROOF → COMPLETED
    cancellation_fee: AWAIT_SELECTION → COMPLETED  (auto-decision, no proof)
    toll_charge    : AWAIT_SELECTION → AWAIT_PROOF → COMPLETED

Adding a new sub-topic
----------------------
1. Add an ISSUE_TYPE section in ``payment_related.md`` with KEY_TERMS.
2. Add an entry to ``_SUB_TOPIC_ROUTING`` below.
3. Implement ``_handle_post_selection_<name>`` and (if needed)
   ``_handle_proof_<name>`` methods.
4. Register the step transitions in ``_FLOW_STEPS``.

Mock data
---------
Two rides are always returned:
  RIDE_001  Koramangala → Indiranagar, Bengaluru  |  Cash   ₹180
  RIDE_002  Bandra West  → Andheri East, Mumbai   |  Online ₹245

Verification rules per sub-topic:
  extra_payment    : cash → fail | online → success
  cancellation_fee : RIDE_001 (driver cancelled) → refund | RIDE_002 (customer cancelled) → deny
  toll_charge      : cash → fail | online → success
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from multi_agent.logger import get_logger
from multi_agent.models import AgentResult, ConversationMessage, ProductConfig

# Project root: two levels up from this file (multi_agent/payment_flow_agent.py)
_PROJECT_ROOT = Path(__file__).parent.parent

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Sub-topic routing table
# Mirrors the ISSUE_TYPE sections in payment_related.md.
# Adding a new sub-topic here (+ handler methods) is all that is needed.
# ---------------------------------------------------------------------------

_SUB_TOPIC_ROUTING: Dict[str, Dict[str, Any]] = {
    "extra_payment": {
        "display": "Extra Payment on Ride",
        "type": "flow",
        "keywords": [
            "extra payment", "extra cash", "overpaid", "overcharged",
            "paid more", "too much", "extra charge", "overpayment",
            "paid extra", "charged more",
        ],
    },
    "cancellation_fee": {
        "display": "Cancellation Fee",
        "type": "flow",
        "keywords": [
            "cancellation fee", "cancellation charge", "cancel fee",
            "charged for cancellation", "cancellation refund",
            "wrongly cancelled", "unfair cancellation",
            "driver cancelled", "cab cancelled", "cancellation",
        ],
    },
    "toll_charge": {
        "display": "Toll Charge",
        "type": "flow",
        "keywords": [
            "toll", "toll charge", "toll fee", "highway charge",
            "expressway charge", "toll deducted", "toll added",
            "extra toll", "unexpected toll",
        ],
    },
    "fare_breakup": {
        "display": "Fare Breakup",
        "type": "rag",
        "document": "products/payment_support/docs/FareBreakup.md",
        "keywords": [
            "fare breakup", "fare breakdown", "fare calculation", "fare calculated",
            "how fare", "base fare", "distance fare", "ride time fare",
            "peak pricing", "surge", "fare components", "fare details",
            "fare explained", "price breakup", "what is fare", "trip fare",
            "advance booking fee", "access fee", "convenience fee",
            "airport charge", "fare structure",
        ],
    },
}

# Steps that require proof upload for each sub-topic.
_PROOF_REQUIRED: set = {"extra_payment", "toll_charge"}

# Broad payment-dispute intent keywords. If NONE of these appear in the
# user's first message, the query is off-topic for this agent.
_DISPUTE_INTENT_KEYWORDS: set = {
    "refund", "charged", "charge", "overcharged", "overpaid", "overpayment",
    "extra payment", "extra cash", "extra charge", "paid more", "paid extra",
    "too much", "cancellation", "cancel", "cancelled", "toll", "fee",
    "dispute", "complaint", "issue", "problem", "wrong", "incorrect",
    "deducted", "money", "amount",
}

# ---------------------------------------------------------------------------
# Mock ride data
# ---------------------------------------------------------------------------

MOCK_RIDES: List[Dict[str, Any]] = [
    {
        "ride_id": "RIDE_001",
        "source": "Koramangala, Bengaluru",
        "destination": "Indiranagar, Bengaluru",
        "driver_name": "Ramesh Kumar",
        "cab_license_plate": "KA 01 AB 2345",
        "total_ride_time": "28 mins",
        "payment_mode": "cash",
        "payment_amount": 180,
        "currency": "₹",
        # Extra ride-level metadata used by specific sub-topic flows
        "_cancellation_by": "driver",
    },
    {
        "ride_id": "RIDE_002",
        "source": "Bandra West, Mumbai",
        "destination": "Andheri East, Mumbai",
        "driver_name": "Suresh Patil",
        "cab_license_plate": "MH 02 CD 6789",
        "total_ride_time": "35 mins",
        "payment_mode": "online",
        "payment_amount": 245,
        "currency": "₹",
        "_cancellation_by": "customer",
    },
]

# ---------------------------------------------------------------------------
# Mock verification helpers
# ---------------------------------------------------------------------------


def _verify_extra_payment(ride: Dict[str, Any]) -> Dict[str, Any]:
    if ride["payment_mode"] == "cash":
        return {
            "success": False,
            "reason": "The payment for this ride was made in cash, so no refund is allowed.",
        }
    return {
        "success": True,
        "reason": None,
        "refund_amount": ride["payment_amount"],
    }


def _verify_cancellation_fee(ride: Dict[str, Any]) -> Dict[str, Any]:
    if ride.get("_cancellation_by") == "driver":
        return {
            "success": True,
            "reason": None,
            "refund_amount": 50,  # standard cancellation fee amount
        }
    return {
        "success": False,
        "reason": (
            "The ride was cancelled by you. As per our cancellation policy, "
            "the cancellation fee is applicable and will not be refunded."
        ),
    }


def _verify_toll_charge(ride: Dict[str, Any]) -> Dict[str, Any]:
    if ride["payment_mode"] == "cash":
        return {
            "success": False,
            "reason": (
                "For cash payments, toll overcharge disputes cannot be processed digitally. "
                "Please contact driver support for cash-based toll disputes."
            ),
        }
    return {
        "success": True,
        "reason": None,
        "refund_amount": 45,  # mock toll overcharge amount
    }


_VERIFIERS = {
    "extra_payment": _verify_extra_payment,
    "cancellation_fee": _verify_cancellation_fee,
    "toll_charge": _verify_toll_charge,
}

# ---------------------------------------------------------------------------
# PaymentFlowAgent
# ---------------------------------------------------------------------------


class PaymentFlowAgent:
    """Stateful guided-conversation agent for ride payment disputes.

    Implements the same duck-type interface as ``ProductAgent`` so it can be
    registered in ``AgentRegistry`` and driven by the LangGraph pipeline
    without any special-casing in graph nodes.
    """

    def __init__(self, config: ProductConfig, *, llm_client=None) -> None:
        self._config = config
        self._llm = llm_client
        self._state_dir = config.workspace_dir / "flow_states"
        self._rag_handlers: Dict[str, Any] = {}  # sub_topic_key → ProductAgent
        self._lock = threading.Lock()
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._init_rag_handlers()
        self._ready = True
        logger.info(
            "PaymentFlowAgent '%s' initialised (state_dir=%s, rag_handlers=%s).",
            self._config.product_name,
            self._state_dir,
            list(self._rag_handlers),
        )

    def _init_rag_handlers(self) -> None:
        """Create and initialize a ProductAgent for each rag-type sub-topic."""
        from multi_agent.models import ProductConfig as PC  # noqa: PLC0415
        from multi_agent.product_agent import ProductAgent  # noqa: PLC0415

        for key, meta in _SUB_TOPIC_ROUTING.items():
            if meta.get("type") != "rag":
                continue
            doc_path = _PROJECT_ROOT / meta["document"]
            if not doc_path.exists():
                logger.warning(
                    "RAG document for sub-topic '%s' not found at %s — skipping.",
                    key, doc_path,
                )
                continue
            sub_config = PC(
                product_name=f"{self._config.product_name}_{key}",
                display_name=meta["display"],
                description="",
                document_paths=[doc_path],
                workspace_dir=self._config.workspace_dir / f"rag_{key}",
            )
            handler = ProductAgent(sub_config, llm_client=self._llm)
            handler.initialize()
            self._rag_handlers[key] = handler
            logger.info("RAG handler initialised for sub-topic '%s'.", key)

    # ------------------------------------------------------------------
    # ProductAgent interface
    # ------------------------------------------------------------------

    @property
    def product_name(self) -> str:
        return self._config.product_name

    @property
    def display_name(self) -> str:
        return self._config.display_name

    @property
    def description(self) -> str:
        return self._config.description

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def doc_ids(self) -> List[str]:
        return []

    # ------------------------------------------------------------------
    # Query entry point
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        history: Optional[List[ConversationMessage]] = None,
        session_id: str = "",
    ) -> AgentResult:
        if not self._ready:
            return AgentResult(
                product_name=self._config.product_name,
                answer="Payment support is not available right now. Please try again.",
                error="Agent not initialised",
            )

        state = self._load_state(session_id)
        step = state.get("step", "INIT")
        sub_topic = state.get("sub_topic")

        logger.info(
            "PaymentFlowAgent | session=%s | step=%s | sub_topic=%s | q=%s",
            session_id, step, sub_topic, question[:80],
        )

        if step == "INIT":
            return self._handle_init(state, session_id, question, history)

        if step == "RAG_ACTIVE":
            return self._handle_rag_active(state, session_id, question, history)

        if step == "AWAIT_CLARIFICATION":
            return self._handle_clarification(state, session_id, question, history)

        if step == "AWAIT_SELECTION":
            return self._handle_selection(state, session_id, question)

        if step == "AWAIT_PROOF":
            return self._handle_proof(state, session_id)

        # COMPLETED or unknown — soft-reset so users can raise a new issue
        self._reset_state(session_id)
        return self._handle_init(
            {"step": "INIT", "sub_topic": None, "selected_ride_id": None},
            session_id,
            question,
            history,
        )

    # ------------------------------------------------------------------
    # INIT — empathise + detect sub-topic
    # ------------------------------------------------------------------

    def _handle_init(
        self,
        state: Dict[str, Any],
        session_id: str,
        question: str,
        history: Optional[List[ConversationMessage]] = None,
    ) -> AgentResult:
        sub_topic = _detect_sub_topic(question)

        # RAG sub-topics are informational — bypass the flow entirely.
        if sub_topic and _SUB_TOPIC_ROUTING[sub_topic].get("type") == "rag":
            state["step"] = "RAG_ACTIVE"
            state["sub_topic"] = sub_topic
            self._save_state(session_id, state)
            return self._handle_rag_query(sub_topic, question, history, session_id)

        # Reject queries with no payment-dispute intent (e.g. general info questions).
        if not _has_dispute_intent(question):
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    "It looks like your question isn't related to this issue type. "
                    "Please type 'end chat' and select the right one."
                ),
                message_type="text",
            )

        if sub_topic:
            state["sub_topic"] = sub_topic
            state["step"] = "AWAIT_SELECTION"
            state["selected_ride_id"] = None
            self._save_state(session_id, state)

            answer = (
                "I'm sorry to hear about this. I'll do my best to get it sorted out for you.\n\n"
                "Here are your recent rides. Please select the one you're reporting:"
            )
            return AgentResult(
                product_name=self._config.product_name,
                answer=answer,
                message_type="ride_list",
                data={"rides": _public_rides()},
            )

        # Sub-topic not detected — ask for clarification
        state["step"] = "AWAIT_CLARIFICATION"
        state["sub_topic"] = None
        self._save_state(session_id, state)

        options = "\n".join(
            f"  {i + 1}. {v['display']}"
            for i, v in enumerate(_SUB_TOPIC_ROUTING.values())
        )
        answer = (
            "I'm sorry you had a bad experience. I want to make sure I help you "
            "with the right issue.\n\n"
            f"Could you tell me which of the following applies?\n{options}\n\n"
            "You can type the number or describe your issue."
        )
        return AgentResult(
            product_name=self._config.product_name,
            answer=answer,
            message_type="text",
        )

    # ------------------------------------------------------------------
    # RAG sub-topic handler — direct answer, no flow steps
    # ------------------------------------------------------------------

    def _handle_rag_query(
        self,
        sub_topic: str,
        question: str,
        history: Optional[List[ConversationMessage]],
        session_id: str,
    ) -> AgentResult:
        handler = self._rag_handlers.get(sub_topic)
        if not handler:
            return AgentResult(
                product_name=self._config.product_name,
                answer="I'm unable to retrieve that information right now. Please try again.",
                message_type="text",
            )
        result = handler.query(question=question, history=history or [], session_id=session_id)
        return AgentResult(
            product_name=self._config.product_name,
            answer=result.answer,
            message_type="text",
        )

    def _handle_rag_active(
        self,
        state: Dict[str, Any],
        session_id: str,
        question: str,
        history: Optional[List[ConversationMessage]],
    ) -> AgentResult:
        """Handle follow-up queries while a RAG sub-topic is active."""
        sub_topic = state.get("sub_topic")
        if sub_topic and sub_topic in self._rag_handlers:
            return self._handle_rag_query(sub_topic, question, history, session_id)
        # Sub-topic lost — reset and re-route
        self._reset_state(session_id)
        return self._handle_init(
            {"step": "INIT", "sub_topic": None, "selected_ride_id": None},
            session_id,
            question,
            history,
        )

    # ------------------------------------------------------------------
    # AWAIT_CLARIFICATION — user picks a sub-topic from the menu
    # ------------------------------------------------------------------

    def _handle_clarification(
        self,
        state: Dict[str, Any],
        session_id: str,
        question: str,
        history: Optional[List[ConversationMessage]] = None,
    ) -> AgentResult:
        sub_topic = _detect_sub_topic(question)

        # RAG sub-topics can be resolved immediately from the clarification step.
        if sub_topic and _SUB_TOPIC_ROUTING[sub_topic].get("type") == "rag":
            state["step"] = "RAG_ACTIVE"
            state["sub_topic"] = sub_topic
            self._save_state(session_id, state)
            return self._handle_rag_query(sub_topic, question, history, session_id)

        # Also accept "1", "2", "3" as menu selections
        if not sub_topic:
            keys = list(_SUB_TOPIC_ROUTING.keys())
            for i, key in enumerate(keys, start=1):
                if str(i) in question:
                    sub_topic = key
                    break

        if not sub_topic:
            # Still unclear — repeat the menu
            options = "\n".join(
                f"  {i + 1}. {v['display']}"
                for i, v in enumerate(_SUB_TOPIC_ROUTING.values())
            )
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    "I didn't quite catch that. Please choose one of the options below:\n"
                    f"{options}"
                ),
                message_type="text",
            )

        state["sub_topic"] = sub_topic
        state["step"] = "AWAIT_SELECTION"
        state["selected_ride_id"] = None
        self._save_state(session_id, state)

        display = _SUB_TOPIC_ROUTING[sub_topic]["display"]
        answer = (
            f"Got it — {display}. Here are your recent rides. "
            "Please select the one you're reporting:"
        )
        return AgentResult(
            product_name=self._config.product_name,
            answer=answer,
            message_type="ride_list",
            data={"rides": _public_rides()},
        )

    # ------------------------------------------------------------------
    # AWAIT_SELECTION — user picks a ride card
    # ------------------------------------------------------------------

    def _handle_selection(
        self, state: Dict[str, Any], session_id: str, question: str
    ) -> AgentResult:
        ride_id = next(
            (r["ride_id"] for r in MOCK_RIDES if r["ride_id"] in question), None
        )

        if not ride_id:
            return AgentResult(
                product_name=self._config.product_name,
                answer="Please tap one of the ride cards above to select the affected ride.",
                message_type="ride_list",
                data={"rides": _public_rides()},
            )

        selected = next(r for r in MOCK_RIDES if r["ride_id"] == ride_id)
        state["selected_ride_id"] = ride_id
        self._save_state(session_id, state)

        sub_topic = state.get("sub_topic", "extra_payment")

        # Cancellation fee: no proof needed — auto-decide immediately
        if sub_topic == "cancellation_fee":
            return self._resolve_cancellation(state, session_id, selected)

        # All other sub-topics: ask for proof
        state["step"] = "AWAIT_PROOF"
        self._save_state(session_id, state)

        answer = (
            f"Got it — the ride from {selected['source']} to {selected['destination']}.\n\n"
            "To process your request, please upload proof of payment "
            "(a screenshot or receipt of the transaction)."
        )
        return AgentResult(
            product_name=self._config.product_name,
            answer=answer,
            message_type="upload_prompt",
            data={"selected_ride": _public_ride(selected)},
        )

    # ------------------------------------------------------------------
    # AWAIT_PROOF — user uploads proof (sentinel __proof_submitted__)
    # ------------------------------------------------------------------

    def _handle_proof(
        self, state: Dict[str, Any], session_id: str
    ) -> AgentResult:
        ride_id = state.get("selected_ride_id")
        ride = next((r for r in MOCK_RIDES if r["ride_id"] == ride_id), None)
        sub_topic = state.get("sub_topic", "extra_payment")

        if not ride:
            self._reset_state(session_id)
            return AgentResult(
                product_name=self._config.product_name,
                answer="I lost track of your selected ride. Let's start over — here are your recent rides:",
                message_type="ride_list",
                data={"rides": _public_rides()},
            )

        verify_fn = _VERIFIERS.get(sub_topic, _verify_extra_payment)
        result = verify_fn(ride)
        state["step"] = "COMPLETED"
        self._save_state(session_id, state)

        return _build_refund_result(self._config.product_name, ride, result)

    # ------------------------------------------------------------------
    # Cancellation fee: resolved right after ride selection
    # ------------------------------------------------------------------

    def _resolve_cancellation(
        self,
        state: Dict[str, Any],
        session_id: str,
        ride: Dict[str, Any],
    ) -> AgentResult:
        result = _verify_cancellation_fee(ride)
        state["step"] = "COMPLETED"
        self._save_state(session_id, state)
        return _build_refund_result(self._config.product_name, ride, result)

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _state_path(self, session_id: str) -> Path:
        safe_id = session_id.replace("/", "_").replace("..", "") or "default"
        return self._state_dir / f"{safe_id}.json"

    def _load_state(self, session_id: str) -> Dict[str, Any]:
        path = self._state_path(session_id)
        with self._lock:
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    pass
        return {"step": "INIT", "sub_topic": None, "selected_ride_id": None}

    def _save_state(self, session_id: str, state: Dict[str, Any]) -> None:
        path = self._state_path(session_id)
        with self._lock:
            path.write_text(
                json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def _reset_state(self, session_id: str) -> None:
        self._save_state(
            session_id,
            {"step": "INIT", "sub_topic": None, "selected_ride_id": None},
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _has_dispute_intent(message: str) -> bool:
    """Return True if *message* contains at least one payment-dispute keyword."""
    text = message.lower()
    return any(kw in text for kw in _DISPUTE_INTENT_KEYWORDS)


def _detect_sub_topic(message: str) -> Optional[str]:
    """Return the best-matching sub-topic key for *message*, or ``None``."""
    text = message.lower()
    # Score each sub-topic by the number of keyword tokens that appear
    scores: Dict[str, int] = {}
    for key, meta in _SUB_TOPIC_ROUTING.items():
        score = sum(1 for kw in meta["keywords"] if kw in text)
        if score:
            scores[key] = score
    if not scores:
        return None
    return max(scores, key=lambda k: scores[k])


def _public_ride(ride: Dict[str, Any]) -> Dict[str, Any]:
    """Strip internal (_-prefixed) fields before sending to the UI."""
    return {k: v for k, v in ride.items() if not k.startswith("_")}


def _public_rides() -> List[Dict[str, Any]]:
    return [_public_ride(r) for r in MOCK_RIDES]


def _build_refund_result(
    product_name: str,
    ride: Dict[str, Any],
    result: Dict[str, Any],
) -> AgentResult:
    if result["success"]:
        refund_amount = result.get("refund_amount", ride["payment_amount"])
        answer = (
            f"Great news! Your refund of {ride['currency']}{refund_amount} "
            "has been successfully initiated. "
            "It will be credited to your account within 2–3 business days. "
            "Is there anything else I can help you with?"
        )
        message_type = "refund_success"
    else:
        answer = (
            "Unfortunately, your refund request could not be processed.\n\n"
            f"Reason: {result['reason']}\n\n"
            "If you have further questions, feel free to ask."
        )
        message_type = "refund_failure"

    return AgentResult(
        product_name=product_name,
        answer=answer,
        message_type=message_type,
        data={"verification": result, "ride": _public_ride(ride)},
    )
