"""DriverFlowAgent — stateful guided-conversation agent for driver complaints.

Flow
----
INIT
  └─→ AWAIT_SELECTION   (show recent rides, ask user to select one)
         └─→ AWAIT_DETAILS    (ask user to describe the issue)
                └─→ COMPLETED (call mock complaint API, show complaint ID)

After COMPLETED the session soft-resets so the user can raise another issue.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from multi_agent.logger import get_logger
from multi_agent.mock_complaint_api import register_complaint
from multi_agent.models import AgentResult, ConversationMessage, ProductConfig
from multi_agent.payment_flow_agent import MOCK_RIDES, _public_ride, _public_rides

logger = get_logger(__name__)


class DriverFlowAgent:
    """Guided complaint-registration agent for driver-related issues.

    Implements the same duck-type interface as ``PaymentFlowAgent`` so it
    integrates with the registry and LangGraph pipeline without any changes
    to the graph code.
    """

    def __init__(self, config: ProductConfig, *, llm_client=None) -> None:
        self._config = config
        self._state_dir = config.workspace_dir / "flow_states"
        self._lock = threading.Lock()
        self._ready = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._ready = True
        logger.info(
            "DriverFlowAgent '%s' initialised (state_dir=%s).",
            self._config.product_name,
            self._state_dir,
        )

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
                answer="Driver support is not available right now. Please try again.",
                error="Agent not initialised",
            )

        state = self._load_state(session_id)
        step = state.get("step", "INIT")

        logger.info(
            "DriverFlowAgent | session=%s | step=%s | q=%s",
            session_id, step, question[:80],
        )

        if step == "INIT":
            return self._handle_init(state, session_id)

        if step == "AWAIT_SELECTION":
            return self._handle_selection(state, session_id, question)

        if step == "AWAIT_DETAILS":
            return self._handle_details(state, session_id, question)

        # COMPLETED or unknown — soft-reset
        self._reset_state(session_id)
        return self._handle_init(
            {"step": "INIT", "selected_ride_id": None, "issue_details": None},
            session_id,
        )

    # ------------------------------------------------------------------
    # INIT — greet and show ride list
    # ------------------------------------------------------------------

    def _handle_init(self, state: Dict[str, Any], session_id: str) -> AgentResult:
        state["step"] = "AWAIT_SELECTION"
        state["selected_ride_id"] = None
        state["issue_details"] = None
        self._save_state(session_id, state)

        return AgentResult(
            product_name=self._config.product_name,
            answer=(
                "I'm sorry to hear you had an issue with your driver. "
                "I'll help you register a complaint.\n\n"
                "Here are your recent rides. Please select the one you're reporting:"
            ),
            message_type="ride_list",
            data={"rides": _public_rides()},
        )

    # ------------------------------------------------------------------
    # AWAIT_SELECTION — user taps a ride card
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
        state["step"] = "AWAIT_DETAILS"
        self._save_state(session_id, state)

        return AgentResult(
            product_name=self._config.product_name,
            answer=(
                f"Got it — the ride from {selected['source']} to {selected['destination']} "
                f"with driver {selected['driver_name']}.\n\n"
                "Please describe the issue in detail so we can investigate and take appropriate action."
            ),
            message_type="text",
        )

    # ------------------------------------------------------------------
    # AWAIT_DETAILS — user describes the issue, register complaint
    # ------------------------------------------------------------------

    def _handle_details(
        self, state: Dict[str, Any], session_id: str, question: str
    ) -> AgentResult:
        if len(question.strip()) < 10:
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    "Could you provide a bit more detail? "
                    "The more information you share, the better we can investigate."
                ),
                message_type="text",
            )

        ride_id = state.get("selected_ride_id")
        ride = next((r for r in MOCK_RIDES if r["ride_id"] == ride_id), None)

        if not ride:
            self._reset_state(session_id)
            return self._handle_init(
                {"step": "INIT", "selected_ride_id": None, "issue_details": None},
                session_id,
            )

        try:
            result = register_complaint(
                session_id=session_id,
                ride=_public_ride(ride),
                issue_details=question,
            )
            complaint_id = result["complaint_id"]
        except Exception as exc:  # noqa: BLE001
            logger.error("Complaint registration failed: %s", exc, exc_info=True)
            return AgentResult(
                product_name=self._config.product_name,
                answer=(
                    "We were unable to register your complaint at this time. "
                    "Please try again or contact support."
                ),
                message_type="text",
                error=str(exc),
            )

        state["step"] = "COMPLETED"
        state["issue_details"] = question
        self._save_state(session_id, state)

        answer = (
            f"Your complaint has been registered successfully.\n\n"
            f"Our team will review the issue and take appropriate action "
            f"against the driver if required. You can track your complaint using the ID above."
        )

        return AgentResult(
            product_name=self._config.product_name,
            answer=answer,
            message_type="complaint_registered",
            data={
                "complaint_id": complaint_id,
                "ride": _public_ride(ride),
            },
        )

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
        return {"step": "INIT", "selected_ride_id": None, "issue_details": None}

    def _save_state(self, session_id: str, state: Dict[str, Any]) -> None:
        path = self._state_path(session_id)
        with self._lock:
            path.write_text(
                json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def _reset_state(self, session_id: str) -> None:
        self._save_state(
            session_id,
            {"step": "INIT", "selected_ride_id": None, "issue_details": None},
        )
