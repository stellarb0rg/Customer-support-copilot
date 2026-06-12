"""
agents/escalation.py — Escalation Agent.

Decides whether a generated response should be escalated to a human support
agent based on the confidence score and the no_results flag.

Why human escalation?
  - AI systems are not infallible. When the knowledge base lacks relevant
    information or the model's confidence is low, routing to a human agent
    ensures the customer still receives accurate help.
  - Transparent escalation with a reason string helps support agents
    understand what the AI attempted and why it couldn't handle the query.

Design decisions:
  - The escalation threshold is configurable via ESCALATION_THRESHOLD env var
    (default 0.5) so it can be tuned without code changes (Requirement 4.5).
  - Category-to-queue mapping routes queries to the most appropriate team:
    billing queries → billing queue, technical → technical tier, etc.
  - This agent is purely deterministic (no LLM call) — fast and reliable.

Requirements: 4.1–4.5, 12.1–12.3
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Maps intent categories to their designated human support queue names.
#: Unmapped categories (including "Other") fall back to "general".
_CATEGORY_TO_QUEUE: dict[str, str] = {
    "Refund_Request": "billing",
    "Technical_Issue": "technical",
    "Account_Issue": "tier1_support",
    "Shipping_Question": "general",
    "Product_Information": "general",
    "Other": "general",
}

#: Valid queue values the escalation agent may return.
VALID_QUEUES: frozenset[str] = frozenset({"tier1_support", "billing", "technical", "general"})


def evaluate_escalation(state: dict[str, Any]) -> dict[str, Any]:
    """
    Determine whether the current response should be escalated to a human agent.

    This agent is fully synchronous and deterministic — no LLM call is made.
    Escalation is triggered by two conditions (Requirement 4.1 and 4.2):

    1. ``confidence_score < ESCALATION_THRESHOLD``
    2. ``no_results is True`` (regardless of confidence score)

    Args:
        state: Current workflow state. Must contain:
            - ``confidence_score`` (float): Response confidence in [0.0, 1.0].
            - ``no_results`` (bool): Whether retrieval found any relevant chunks.
            - ``category`` (str): Query category for queue routing.

    Returns:
        Partial state update dict with:
            - ``escalated`` (bool): Whether escalation was triggered.
            - ``escalation_reason`` (str): Human-readable reason (empty if not escalated).
            - ``suggested_queue`` (str): Support queue to route to.
    """
    confidence_score: float = float(state.get("confidence_score", 0.0))
    no_results: bool = bool(state.get("no_results", False))
    category: str = state.get("category", "Other")

    # Read the threshold from settings (configurable via env var).
    threshold: float = settings.ESCALATION_THRESHOLD

    # ------------------------------------------------------------------
    # Escalation condition 1: no relevant documents were found.
    # This supersedes the confidence check — if there's nothing to base
    # an answer on, we must escalate regardless of the score (Requirement 4.2).
    # ------------------------------------------------------------------
    if no_results:
        reason = (
            "No relevant documents were found in the knowledge base to answer "
            "this query. A human agent can research this further."
        )
        queue = _resolve_queue(category)
        logger.info(
            "Escalating (no_results=True) → queue=%r, category=%r", queue, category
        )
        return _build_escalation_result(escalated=True, reason=reason, queue=queue)

    # ------------------------------------------------------------------
    # Escalation condition 2: confidence score is below the threshold.
    # Low confidence means the answer may be inaccurate or incomplete,
    # so a human agent should review before the customer is misled.
    # ------------------------------------------------------------------
    if confidence_score < threshold:
        reason = (
            f"Response confidence ({confidence_score:.3f}) is below the "
            f"escalation threshold ({threshold:.3f}). The answer may not be "
            "sufficiently reliable for this query."
        )
        queue = _resolve_queue(category)
        logger.info(
            "Escalating (confidence=%.3f < threshold=%.3f) → queue=%r",
            confidence_score,
            threshold,
            queue,
        )
        return _build_escalation_result(escalated=True, reason=reason, queue=queue)

    # ------------------------------------------------------------------
    # No escalation needed — confidence is acceptable and results exist.
    # ------------------------------------------------------------------
    logger.info(
        "No escalation (confidence=%.3f ≥ threshold=%.3f, no_results=False)",
        confidence_score,
        threshold,
    )
    return _build_escalation_result(escalated=False, reason="", queue="general")


def _resolve_queue(category: str) -> str:
    """
    Map a query category to its corresponding human support queue.

    Args:
        category: The intent category string (e.g. "Refund_Request").

    Returns:
        A valid queue name string. Falls back to "general" for unknown categories.
    """
    # Look up the category in the mapping; default to "general" for unknowns.
    return _CATEGORY_TO_QUEUE.get(category, "general")


def _build_escalation_result(
    escalated: bool,
    reason: str,
    queue: str,
) -> dict[str, Any]:
    """
    Build the standard escalation output dict (Requirement 4.3).

    Args:
        escalated: Whether to escalate.
        reason: Human-readable escalation reason; empty string if not escalated.
        queue: Target support queue name.

    Returns:
        Dict with ``escalated``, ``escalation_reason``, ``suggested_queue``.
    """
    # Ensure the queue is always one of the valid values.
    safe_queue = queue if queue in VALID_QUEUES else "general"

    return {
        "escalated": escalated,
        "escalation_reason": reason,
        "suggested_queue": safe_queue,
    }
