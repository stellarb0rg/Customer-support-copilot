"""
tests/test_escalation.py — Unit and property-based tests for agents/escalation.py

Covers:
- Output schema: required keys and types (Requirement 4.3, 12.5)
- Escalation on low confidence (Requirement 4.1)
- Escalation on no_results=True regardless of confidence (Requirement 4.2)
- No escalation when above threshold (Requirement 4.4)
- Valid suggested_queue values (Requirement 4.3)
- Property 9: Below-threshold confidence always escalates
- Property 10: no_results always escalates
- Property 11: Output schema always complete

Requirements: 4.1–4.5, 12.5
"""

from __future__ import annotations

import os

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

from agents.escalation import evaluate_escalation, VALID_QUEUES

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(confidence: float, no_results: bool, category: str = "Other") -> dict:
    return {
        "confidence_score": confidence,
        "no_results": no_results,
        "category": category,
    }


# ---------------------------------------------------------------------------
# Output schema tests (Requirement 4.3, 12.5)
# ---------------------------------------------------------------------------

class TestEscalationOutputSchema:
    """evaluate_escalation must always return the three required keys."""

    def test_keys_present_when_escalated(self):
        result = evaluate_escalation(_state(0.1, False))
        assert "escalated" in result
        assert "escalation_reason" in result
        assert "suggested_queue" in result

    def test_keys_present_when_not_escalated(self):
        result = evaluate_escalation(_state(0.9, False))
        assert "escalated" in result
        assert "escalation_reason" in result
        assert "suggested_queue" in result

    def test_escalated_is_bool(self):
        result = evaluate_escalation(_state(0.1, False))
        assert isinstance(result["escalated"], bool)

    def test_reason_is_string(self):
        result = evaluate_escalation(_state(0.1, False))
        assert isinstance(result["escalation_reason"], str)

    def test_queue_is_valid(self):
        result = evaluate_escalation(_state(0.1, False))
        assert result["suggested_queue"] in VALID_QUEUES


# ---------------------------------------------------------------------------
# Escalation conditions
# ---------------------------------------------------------------------------

class TestEscalationConditions:
    """Verify the two escalation trigger conditions."""

    def test_low_confidence_triggers_escalation(self):
        """Confidence below 0.5 (default threshold) must escalate."""
        result = evaluate_escalation(_state(0.3, False))
        assert result["escalated"] is True
        assert len(result["escalation_reason"]) > 0

    def test_no_results_triggers_escalation(self):
        """no_results=True must escalate regardless of confidence."""
        result = evaluate_escalation(_state(0.9, True))
        assert result["escalated"] is True

    def test_above_threshold_no_escalation(self):
        """Confidence >= 0.5 with results should NOT escalate (Requirement 4.4)."""
        result = evaluate_escalation(_state(0.8, False))
        assert result["escalated"] is False
        assert result["escalation_reason"] == ""

    def test_no_results_overrides_high_confidence(self):
        """Even a very high confidence score does not prevent escalation when no_results."""
        result = evaluate_escalation(_state(1.0, True))
        assert result["escalated"] is True

    def test_boundary_at_exact_threshold(self):
        """Confidence exactly at the threshold (0.5) should NOT escalate (not strictly less)."""
        result = evaluate_escalation(_state(0.5, False))
        assert result["escalated"] is False


# ---------------------------------------------------------------------------
# Queue routing
# ---------------------------------------------------------------------------

class TestQueueRouting:
    """Verify category-to-queue mapping."""

    @pytest.mark.parametrize("category,expected_queue", [
        ("Refund_Request", "billing"),
        ("Technical_Issue", "technical"),
        ("Account_Issue", "tier1_support"),
        ("Shipping_Question", "general"),
        ("Product_Information", "general"),
        ("Other", "general"),
    ])
    def test_category_maps_to_correct_queue(self, category: str, expected_queue: str):
        result = evaluate_escalation(_state(0.1, False, category=category))
        assert result["suggested_queue"] == expected_queue

    def test_unknown_category_defaults_to_general(self):
        result = evaluate_escalation(_state(0.1, False, category="UnknownCategory"))
        assert result["suggested_queue"] == "general"


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

class TestEscalationProperties:
    """
    Property 9, 10, 11 — property-based tests for the escalation agent.
    """

    @given(st.floats(min_value=0.0, max_value=0.4999))
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
    def test_property_9_low_confidence_always_escalates(self, confidence: float):
        """
        Property 9: Below-threshold confidence always triggers escalation.
        Validates: Requirements 4.1
        # Feature: ai-customer-support-copilot, Property 9
        """
        result = evaluate_escalation(_state(confidence, False))
        assert result["escalated"] is True
        assert len(result["escalation_reason"]) > 0

    @given(st.floats(min_value=0.0, max_value=1.0))
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
    def test_property_10_no_results_always_escalates(self, confidence: float):
        """
        Property 10: no_results flag always triggers escalation regardless of score.
        Validates: Requirements 4.2
        # Feature: ai-customer-support-copilot, Property 10
        """
        result = evaluate_escalation(_state(confidence, True))
        assert result["escalated"] is True

    @given(
        confidence=st.floats(min_value=0.0, max_value=1.0),
        no_results=st.booleans(),
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
    def test_property_11_output_schema_always_complete(
        self, confidence: float, no_results: bool
    ):
        """
        Property 11: Escalation output schema is always complete and valid.
        Validates: Requirements 4.3, 4.4
        # Feature: ai-customer-support-copilot, Property 11
        """
        result = evaluate_escalation(_state(confidence, no_results))

        # All three required keys must be present.
        assert "escalated" in result
        assert "escalation_reason" in result
        assert "suggested_queue" in result

        # Types must be correct.
        assert isinstance(result["escalated"], bool)
        assert isinstance(result["escalation_reason"], str)
        assert isinstance(result["suggested_queue"], str)

        # Queue must be one of the valid values.
        assert result["suggested_queue"] in VALID_QUEUES

        # When not escalated, reason must be empty string (Requirement 4.4).
        if not result["escalated"]:
            assert result["escalation_reason"] == ""
