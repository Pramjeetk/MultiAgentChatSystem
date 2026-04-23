"""Mock complaint registration API.

Simulates an external complaint management system.
In production, replace ``register_complaint`` with a real HTTP call.
"""
from __future__ import annotations

import random
import string
from typing import Any, Dict

from multi_agent.logger import get_logger

logger = get_logger(__name__)


def register_complaint(
    session_id: str,
    ride: Dict[str, Any],
    issue_details: str,
) -> Dict[str, Any]:
    """Register a driver complaint and return a complaint ID.

    Args:
        session_id:    Session identifier for tracing.
        ride:          Public ride dict (no internal _ fields).
        issue_details: User-provided description of the issue.

    Returns:
        dict with keys:
            complaint_id (str): 10-character alphanumeric ID.
            status (str):       Always ``"registered"``.
            ride_id (str):      Echoed from the ride dict.
    """
    complaint_id = _generate_complaint_id()

    logger.info(
        "MockComplaintAPI | session=%s | ride=%s | complaint_id=%s",
        session_id,
        ride.get("ride_id"),
        complaint_id,
    )

    return {
        "complaint_id": complaint_id,
        "status": "registered",
        "ride_id": ride.get("ride_id"),
    }


def _generate_complaint_id() -> str:
    """Return a random 10-character alphanumeric string in uppercase."""
    chars = string.ascii_uppercase + string.digits
    return "".join(random.choices(chars, k=10))
