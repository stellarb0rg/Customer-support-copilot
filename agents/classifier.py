"""
agents/classifier.py — Query Classifier Agent.

Classifies an incoming customer query into one of six predefined categories
using an LLM (OpenAI gpt-4o-mini by default). Returns a structured JSON result
with category, confidence score, and reasoning.

Why a dedicated classification agent?
  - Routing the query to the right category improves retrieval accuracy by
    allowing the Retrieval Agent to filter the ChromaDB collection to relevant
    documents only (e.g. only search refund docs for refund questions).
  - Keeping classification separate from retrieval and response generation
    makes each agent testable in isolation.

Requirements: 1.1–1.6, 12.1–12.3
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: The six valid query categories. "Other" is the catch-all / fallback.
VALID_CATEGORIES: list[str] = [
    "Product_Information",
    "Refund_Request",
    "Technical_Issue",
    "Shipping_Question",
    "Account_Issue",
    "Other",
]

#: Minimum confidence a top category must reach to be returned as-is.
#: If no category meets this threshold we fall back to "Other".
_MIN_CONFIDENCE: float = 0.5

#: Maximum number of seconds to wait for the LLM to respond.
_TIMEOUT_SECONDS: float = 10.0

# ---------------------------------------------------------------------------
# System prompt for the LLM classifier
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a customer support query classifier. Your task is to classify the
incoming customer message into exactly ONE of these categories:

1. Product_Information  – questions about product specs, pricing, availability
2. Refund_Request       – requests for refunds, returns, or exchanges
3. Technical_Issue      – app bugs, connectivity issues, error codes
4. Shipping_Question    – delivery times, tracking, shipping costs
5. Account_Issue        – login, registration, password, account settings
6. Other                – anything that does not fit the above

Respond ONLY with a valid JSON object using this exact schema:
{
  "category": "<one of the six categories above>",
  "confidence": <float between 0.0 and 1.0>,
  "reasoning": "<brief explanation, max 500 characters>"
}

Do not include any text outside the JSON object.
"""


def classify_query(state: dict[str, Any]) -> dict[str, Any]:
    """
    Classify the customer query in the workflow state into one of six categories.

    This is the synchronous entry-point used by LangGraph nodes. Internally it
    runs the async ``_classify_async`` coroutine with ``asyncio.run`` (or the
    running event loop when one exists).

    Args:
        state: The current LangGraph workflow state dict. Must contain the key
            ``"query"`` (str).

    Returns:
        A dict with partial state updates:
            - ``category`` (str): One of the six valid Category values.
            - ``classification_confidence`` (float): 0.0–1.0.
            - ``classification_reasoning`` (str): ≤ 500 chars.
    """
    query: str = state.get("query", "")
    return asyncio.run(_classify_async(query))


async def _classify_async(query: str) -> dict[str, Any]:
    """
    Async implementation of the classification logic.

    Handles all guard conditions before making the LLM call, so the LLM is
    never called for invalid or trivially unclassifiable inputs.

    Args:
        query: The raw customer query string.

    Returns:
        Partial state update dict with ``category``, ``classification_confidence``,
        and ``classification_reasoning``.
    """
    # ------------------------------------------------------------------
    # Guard 1: Empty / whitespace-only input (Requirement 1.3).
    # Return "Other" immediately — never call the LLM for blank queries.
    # ------------------------------------------------------------------
    if not query or not query.strip():
        logger.debug("Empty/whitespace query — returning Other immediately.")
        return _build_result(
            category="Other",
            confidence=0.0,
            reasoning="Query is empty or contains only whitespace.",
        )

    # ------------------------------------------------------------------
    # LLM call wrapped in a timeout (Requirement 1.4 / 1.5).
    # asyncio.wait_for cancels the coroutine if it exceeds _TIMEOUT_SECONDS.
    # ------------------------------------------------------------------
    try:
        result = await asyncio.wait_for(
            _call_llm(query),
            timeout=_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        # Requirement 1.5: timeout → return Other with confidence 0.0.
        logger.warning("Classification timed out after %.1f s for query: %.80r", _TIMEOUT_SECONDS, query)
        return _build_result(
            category="Other",
            confidence=0.0,
            reasoning="Classification timeout: LLM did not respond within the allowed time.",
        )
    except Exception as exc:
        # Unexpected LLM error — degrade gracefully rather than crash the pipeline.
        logger.error("Classification LLM call failed: %s", exc, exc_info=True)
        return _build_result(
            category="Other",
            confidence=0.0,
            reasoning=f"Classification failed due to an unexpected error: {type(exc).__name__}",
        )

    # ------------------------------------------------------------------
    # Guard 2: Low-confidence fallback (Requirement 1.6).
    # If the best category returned by the LLM is below the minimum
    # confidence threshold, override with "Other".
    # ------------------------------------------------------------------
    if result["category"] != "Other" and result["classification_confidence"] < _MIN_CONFIDENCE:
        logger.debug(
            "Low confidence (%.3f < %.3f) for category %r — falling back to Other.",
            result["classification_confidence"],
            _MIN_CONFIDENCE,
            result["category"],
        )
        return _build_result(
            category="Other",
            confidence=result["classification_confidence"],
            reasoning=(
                f"No category reached the minimum confidence threshold of {_MIN_CONFIDENCE}. "
                f"Best candidate was '{result['category']}' with confidence "
                f"{result['classification_confidence']:.3f}."
            ),
        )

    return result


async def _call_llm(query: str) -> dict[str, Any]:
    """
    Call the OpenAI LLM and parse the JSON classification response.

    Args:
        query: Validated, non-empty customer query.

    Returns:
        Partial state update dict with ``category``, ``classification_confidence``,
        ``classification_reasoning``.

    Raises:
        ValueError: If the LLM response is not valid JSON or does not conform
            to the expected schema.
        Exception: Re-raises any network/API exception from ChatOpenAI.
    """
    # Instantiate the LLM client using the configured model and API key.
    # ChatOpenAI is stateless; creating it per-call is fine for this use case.
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        temperature=0,  # Deterministic output — classification should not be creative.
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]

    # ainvoke is the async version of invoke — compatible with asyncio.wait_for.
    response = await llm.ainvoke(messages)
    raw_text: str = response.content.strip()

    # Parse the LLM's JSON response.
    try:
        parsed: dict = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned non-JSON response: {raw_text[:200]!r}") from exc

    # Validate the parsed response has required fields.
    category: str = parsed.get("category", "Other")
    confidence: float = float(parsed.get("confidence", 0.0))
    reasoning: str = str(parsed.get("reasoning", ""))[:500]

    # Normalise the category — if the LLM returns something unexpected, use Other.
    if category not in VALID_CATEGORIES:
        logger.warning("LLM returned unknown category %r — mapping to Other.", category)
        category = "Other"

    # Clamp confidence to [0.0, 1.0] in case the LLM returns an out-of-range value.
    confidence = max(0.0, min(1.0, confidence))

    return _build_result(category=category, confidence=confidence, reasoning=reasoning)


def _build_result(category: str, confidence: float, reasoning: str) -> dict[str, Any]:
    """
    Build the standard partial-state-update dict returned by the classifier.

    Args:
        category: One of the six valid Category values.
        confidence: Float in [0.0, 1.0].
        reasoning: Explanation string, max 500 characters.

    Returns:
        Dict with keys ``category``, ``classification_confidence``,
        ``classification_reasoning``.
    """
    return {
        "category": category,
        "classification_confidence": confidence,
        "classification_reasoning": reasoning[:500],
    }
