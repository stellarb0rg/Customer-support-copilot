"""
tests/test_orchestrator.py — Unit tests for workflows/orchestrator.py

Covers:
- run_pipeline returns a dict with all required WorkflowState keys
- render() returns a valid Mermaid string
- Exception in an agent node does not crash the orchestrator
- Pipeline fallback state has correct values on error

Requirements: 5.1–5.7, 12.5
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

# Import after env var is set.
from workflows.orchestrator import run_pipeline, render, WorkflowState, FALLBACK_MESSAGE

# ---------------------------------------------------------------------------
# Required state keys
# ---------------------------------------------------------------------------

REQUIRED_KEYS = {
    "query",
    "session_id",
    "category",
    "classification_confidence",
    "classification_reasoning",
    "retrieved_chunks",
    "no_results",
    "retrieval_error",
    "response",
    "citations",
    "confidence_score",
    "escalated",
    "escalation_reason",
    "suggested_queue",
}


# ---------------------------------------------------------------------------
# Mocked pipeline helpers
# ---------------------------------------------------------------------------

def _mock_classifier(state):
    return {
        "category": "Refund_Request",
        "classification_confidence": 0.9,
        "classification_reasoning": "Looks like a refund query.",
    }


def _mock_retrieval(state):
    return {
        "retrieved_chunks": [
            {
                "id": "refund_policy.txt_chunk_0",
                "document": "Return within 30 days.",
                "metadata": {"source_document": "refund_policy.txt", "chunk_index": 0},
                "similarity_score": 0.85,
            }
        ],
        "no_results": False,
        "retrieval_error": None,
    }


def _mock_response(state):
    return {
        "response": "You can return items within 30 days.",
        "citations": [
            {
                "source_document": "refund_policy.txt",
                "chunk_index": 0,
                "similarity_score": 0.85,
            }
        ],
        "confidence_score": 0.85,
    }


def _mock_escalation(state):
    return {
        "escalated": False,
        "escalation_reason": "",
        "suggested_queue": "general",
    }


def _raising_classifier(state):
    raise RuntimeError("Simulated classifier crash")


# ---------------------------------------------------------------------------
# Tests — required key presence (Requirement 5.2, 12.5)
# ---------------------------------------------------------------------------

class TestRunPipelineOutputSchema:
    """run_pipeline must always return a dict with all required state keys."""

    def test_all_required_keys_present(self):
        """Full mocked pipeline — all keys must be present in the result."""
        with (
            patch("agents.classifier.classify_query", side_effect=_mock_classifier),
            patch("agents.retrieval.retrieve_chunks", side_effect=_mock_retrieval),
            patch("agents.response.generate_response", side_effect=_mock_response),
            patch("agents.escalation.evaluate_escalation", side_effect=_mock_escalation),
        ):
            result = run_pipeline(query="I want a refund", session_id="test-session")

        missing = REQUIRED_KEYS - set(result.keys())
        assert not missing, f"Missing state keys: {missing}"

    def test_all_values_have_correct_types(self):
        """Key types in the returned state must match the WorkflowState schema."""
        with (
            patch("agents.classifier.classify_query", side_effect=_mock_classifier),
            patch("agents.retrieval.retrieve_chunks", side_effect=_mock_retrieval),
            patch("agents.response.generate_response", side_effect=_mock_response),
            patch("agents.escalation.evaluate_escalation", side_effect=_mock_escalation),
        ):
            result = run_pipeline(query="I want a refund", session_id="test-session")

        assert isinstance(result["query"], str)
        assert isinstance(result["session_id"], str)
        assert isinstance(result["category"], str)
        assert isinstance(result["retrieved_chunks"], list)
        assert isinstance(result["no_results"], bool)
        assert isinstance(result["response"], str)
        assert isinstance(result["citations"], list)
        assert isinstance(result["confidence_score"], float)
        assert isinstance(result["escalated"], bool)
        assert isinstance(result["escalation_reason"], str)
        assert isinstance(result["suggested_queue"], str)


# ---------------------------------------------------------------------------
# Tests — error handling (Requirement 5.3, 5.4)
# ---------------------------------------------------------------------------

class TestPipelineErrorHandling:
    """Errors in agent nodes must not crash the orchestrator."""

    def test_exception_in_classifier_does_not_crash(self):
        """An exception in classify_query must be caught; pipeline completes."""
        with patch("agents.classifier.classify_query", side_effect=_raising_classifier):
            # Should not raise — run_pipeline always returns a state dict.
            result = run_pipeline(query="test", session_id="err-session")

        assert isinstance(result, dict)
        assert all(k in result for k in REQUIRED_KEYS)

    def test_exception_sets_fallback_state(self):
        """On error, confidence_score must be 0.0 and escalated must be False (Req 5.4)."""
        with patch("agents.classifier.classify_query", side_effect=_raising_classifier):
            result = run_pipeline(query="test", session_id="err-session")

        # Orchestrator should set these safe default values on error.
        assert result["confidence_score"] == 0.0
        assert result["escalated"] is False

    def test_exception_returns_fallback_message(self):
        """On a total pipeline failure, response should be the FALLBACK_MESSAGE."""
        def crash_everything(state):
            raise RuntimeError("total failure")

        with (
            patch("agents.classifier.classify_query", side_effect=crash_everything),
        ):
            result = run_pipeline(query="test", session_id="err-session")

        assert result["response"] == FALLBACK_MESSAGE


# ---------------------------------------------------------------------------
# Tests — render() method (Requirement 5.5)
# ---------------------------------------------------------------------------

class TestRenderMermaid:
    """render() must return a valid Mermaid diagram string."""

    def test_render_returns_string(self):
        assert isinstance(render(), str)

    def test_render_contains_mermaid_prefix(self):
        """Mermaid diagrams start with 'flowchart' or 'graph'."""
        diagram = render()
        assert diagram.strip().startswith("flowchart") or diagram.strip().startswith("graph"), \
            f"Expected Mermaid prefix, got: {diagram[:60]!r}"

    def test_render_contains_all_nodes(self):
        """The diagram must mention all four agent nodes."""
        diagram = render()
        for node in ("classify", "retrieve", "respond", "escalate"):
            assert node in diagram.lower(), f"Node '{node}' missing from Mermaid diagram"
