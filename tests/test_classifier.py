"""
tests/test_classifier.py — Unit tests for agents/classifier.py

Covers:
- Output schema: required keys and types
- Empty/whitespace guard (returns Other, confidence=0.0)
- Low-confidence fallback (returns Other)
- Timeout fallback (returns Other)
- Valid category values

All LLM calls are mocked so no OpenAI API key is needed.

Requirements: 1.1–1.6, 12.5
"""

from __future__ import annotations

import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

from agents.classifier import classify_query, VALID_CATEGORIES, _build_result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_llm_response(category: str, confidence: float, reasoning: str = "test") -> MagicMock:
    """Build a mock ChatOpenAI response object."""
    import json
    mock_response = MagicMock()
    mock_response.content = json.dumps({
        "category": category,
        "confidence": confidence,
        "reasoning": reasoning,
    })
    return mock_response


# ---------------------------------------------------------------------------
# Output schema tests (Requirement 1.1, 1.2, 12.5)
# ---------------------------------------------------------------------------

class TestClassifierOutputSchema:
    """The classifier must always return the three required keys with correct types."""

    def test_output_has_required_keys(self):
        """classify_query must return dict with category, classification_confidence, classification_reasoning."""
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Refund_Request", 0.9)
            )
            mock_llm_cls.return_value = mock_llm

            result = classify_query({"query": "I want a refund"})

        assert "category" in result
        assert "classification_confidence" in result
        assert "classification_reasoning" in result

    def test_category_is_string(self):
        """category must be a str."""
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Shipping_Question", 0.85)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "where is my package"})

        assert isinstance(result["category"], str)

    def test_confidence_is_float(self):
        """classification_confidence must be a float."""
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Technical_Issue", 0.7)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "the app crashes"})

        assert isinstance(result["classification_confidence"], float)

    def test_reasoning_is_string(self):
        """classification_reasoning must be a str."""
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Account_Issue", 0.8)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "I can't log in"})

        assert isinstance(result["classification_reasoning"], str)

    def test_category_is_valid(self):
        """category must be one of the six valid values."""
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Product_Information", 0.9)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "tell me about the earbuds"})

        assert result["category"] in VALID_CATEGORIES

    def test_confidence_in_valid_range(self):
        """classification_confidence must be in [0.0, 1.0]."""
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Other", 0.3)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "hello"})

        assert 0.0 <= result["classification_confidence"] <= 1.0

    def test_reasoning_max_500_chars(self):
        """classification_reasoning must be at most 500 characters."""
        long_reasoning = "x" * 600
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Other", 0.5, long_reasoning)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "something"})

        assert len(result["classification_reasoning"]) <= 500


# ---------------------------------------------------------------------------
# Empty/whitespace guard tests (Requirement 1.3)
# ---------------------------------------------------------------------------

class TestWhitespaceGuard:
    """Empty or whitespace queries must short-circuit without calling the LLM."""

    def test_empty_string_returns_other(self):
        result = classify_query({"query": ""})
        assert result["category"] == "Other"
        assert result["classification_confidence"] == 0.0

    def test_whitespace_only_returns_other(self):
        result = classify_query({"query": "   \n\t  "})
        assert result["category"] == "Other"
        assert result["classification_confidence"] == 0.0

    def test_empty_reasoning_is_nonempty(self):
        """Reasoning for empty input should describe the invalid input."""
        result = classify_query({"query": ""})
        assert len(result["classification_reasoning"]) > 0


# ---------------------------------------------------------------------------
# Low-confidence fallback (Requirement 1.6)
# ---------------------------------------------------------------------------

class TestLowConfidenceFallback:
    """When best confidence < 0.5, classifier should return Other."""

    def test_low_confidence_returns_other(self):
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            # Return a non-Other category with confidence below threshold
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Refund_Request", 0.3)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "something vague"})

        assert result["category"] == "Other"

    def test_above_threshold_keeps_category(self):
        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(
                return_value=_make_llm_response("Refund_Request", 0.8)
            )
            mock_llm_cls.return_value = mock_llm
            result = classify_query({"query": "I want my money back"})

        assert result["category"] == "Refund_Request"


# ---------------------------------------------------------------------------
# Timeout fallback (Requirement 1.4, 1.5)
# ---------------------------------------------------------------------------

class TestTimeoutFallback:
    """On timeout the classifier must return Other/0.0."""

    def test_timeout_returns_other(self):
        async def slow_invoke(*args, **kwargs):
            await asyncio.sleep(100)  # Simulate very slow LLM

        with patch("agents.classifier.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.ainvoke = AsyncMock(side_effect=slow_invoke)
            mock_llm_cls.return_value = mock_llm

            # Patch the timeout to 0.01 s so the test runs quickly.
            with patch("agents.classifier._TIMEOUT_SECONDS", 0.01):
                result = classify_query({"query": "test query"})

        assert result["category"] == "Other"
        assert result["classification_confidence"] == 0.0
        assert "timeout" in result["classification_reasoning"].lower()


# ---------------------------------------------------------------------------
# _build_result helper
# ---------------------------------------------------------------------------

class TestBuildResult:
    """The _build_result helper must produce correctly shaped dicts."""

    def test_keys_present(self):
        r = _build_result("Other", 0.0, "reason")
        assert set(r.keys()) == {"category", "classification_confidence", "classification_reasoning"}

    def test_reasoning_truncated_at_500(self):
        r = _build_result("Other", 0.0, "x" * 600)
        assert len(r["classification_reasoning"]) == 500
