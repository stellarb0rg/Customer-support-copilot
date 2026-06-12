"""
workflows/orchestrator.py — LangGraph Multi-Agent Workflow Orchestrator.

Defines the complete customer support pipeline as a LangGraph StateGraph.
The workflow routes every query through four agents in sequence:

    Query_Classifier → Retrieval_Agent → Response_Agent → Escalation_Agent
                                                                  ↓
                                              (escalated?) → Escalation Output
                                              (else)       → Standard Output

Why LangGraph instead of simple function chaining?
  - StateGraph makes the pipeline explicit and visualisable as a Mermaid diagram.
  - Typed state prevents silent key-name bugs between agents.
  - Conditional edges make branching logic (escalate vs. standard) declarative.
  - Error handlers and timeouts are cleanly integrated at the orchestrator level.
  - The graph can be easily extended with new nodes without touching agent code.

Requirements: 5.1–5.7, 12.1–12.3
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional, TypedDict

from langgraph.graph import StateGraph, END

from app.config import settings, FALLBACK_MESSAGE
from agents.classifier import classify_query
from agents.retrieval import retrieve_chunks
from agents.response import generate_response
from agents.escalation import evaluate_escalation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Typed workflow state
# ---------------------------------------------------------------------------


class WorkflowState(TypedDict):
    """
    Typed dictionary representing the full pipeline state.

    Every agent reads from and writes to this shared state object.
    Using TypedDict catches key-name typos at type-check time.

    Attributes:
        query: The raw customer question.
        session_id: UUID v4 conversation identifier.
        category: Intent category assigned by the Query Classifier.
        classification_confidence: Classifier confidence score [0.0, 1.0].
        classification_reasoning: Short text explaining the classification.
        retrieved_chunks: List of chunk dicts from the Retrieval Agent.
        no_results: True when no chunk met the similarity threshold.
        retrieval_error: Error message if retrieval failed; None otherwise.
        response: Generated answer text.
        citations: Source references backing the response.
        confidence_score: Mean similarity of cited chunks [0.0, 1.0].
        escalated: Whether the query was routed to human support.
        escalation_reason: Why escalation was triggered; empty if not.
        suggested_queue: Target human support queue name.
    """

    query: str
    session_id: str
    # After Query Classifier
    category: str
    classification_confidence: float
    classification_reasoning: str
    # After Retrieval Agent
    retrieved_chunks: list[dict]
    no_results: bool
    retrieval_error: Optional[str]
    # After Response Agent
    response: str
    citations: list[dict]
    confidence_score: float
    # After Escalation Agent
    escalated: bool
    escalation_reason: str
    suggested_queue: str


# ---------------------------------------------------------------------------
# Default (fallback) state values
# ---------------------------------------------------------------------------

def _default_state(query: str = "", session_id: str = "") -> WorkflowState:
    """Return a WorkflowState with all fields initialised to safe defaults."""
    return WorkflowState(
        query=query,
        session_id=session_id,
        category="Other",
        classification_confidence=0.0,
        classification_reasoning="",
        retrieved_chunks=[],
        no_results=True,
        retrieval_error=None,
        response=FALLBACK_MESSAGE,
        citations=[],
        confidence_score=0.0,
        escalated=False,
        escalation_reason="",
        suggested_queue="general",
    )


# ---------------------------------------------------------------------------
# Node wrappers with per-agent error handling
# ---------------------------------------------------------------------------

def _node_classify(state: WorkflowState) -> dict[str, Any]:
    """
    LangGraph node: run the Query Classifier agent.

    On exception, returns safe defaults (category=Other, confidence=0.0)
    so the pipeline continues rather than crashing (Requirement 5.3).
    """
    try:
        return classify_query(state)
    except Exception as exc:
        logger.error("classify_query node raised: %s", exc, exc_info=True)
        # Return safe defaults so the next node can still execute.
        return {
            "category": "Other",
            "classification_confidence": 0.0,
            "classification_reasoning": f"Classification error: {type(exc).__name__}",
        }


def _node_retrieve(state: WorkflowState) -> dict[str, Any]:
    """
    LangGraph node: run the Retrieval Agent.

    On exception, returns empty results so the Response Agent can still
    produce a "no results found" response (Requirement 5.3).
    """
    try:
        return retrieve_chunks(state)
    except Exception as exc:
        logger.error("retrieve_chunks node raised: %s", exc, exc_info=True)
        return {
            "retrieved_chunks": [],
            "no_results": True,
            "retrieval_error": f"Retrieval error: {type(exc).__name__}",
        }


def _node_respond(state: WorkflowState) -> dict[str, Any]:
    """
    LangGraph node: run the Response Agent.

    On exception, returns the FALLBACK_MESSAGE (Requirement 5.3 / 5.4).
    """
    try:
        return generate_response(state)
    except Exception as exc:
        logger.error("generate_response node raised: %s", exc, exc_info=True)
        return {
            "response": FALLBACK_MESSAGE,
            "citations": [],
            "confidence_score": 0.0,
        }


def _node_escalate(state: WorkflowState) -> dict[str, Any]:
    """
    LangGraph node: run the Escalation Agent.

    On exception, defaults to non-escalated to avoid falsely routing
    good answers to human support (Requirement 5.3 / 5.4).
    """
    try:
        return evaluate_escalation(state)
    except Exception as exc:
        logger.error("evaluate_escalation node raised: %s", exc, exc_info=True)
        return {
            "escalated": False,
            "escalation_reason": f"Escalation check error: {type(exc).__name__}",
            "suggested_queue": "general",
        }


def _node_standard_output(state: WorkflowState) -> dict[str, Any]:
    """
    LangGraph node: terminal node for non-escalated responses.

    This is a pass-through — state is already fully populated by the time
    we reach this node. Its presence makes the graph visualisation clearer.
    """
    return {}


def _node_escalation_output(state: WorkflowState) -> dict[str, Any]:
    """
    LangGraph node: terminal node for escalated responses.

    Pass-through node. The escalation notice will be surfaced by the
    API and frontend based on the ``escalated`` flag in the state.
    """
    return {}


# ---------------------------------------------------------------------------
# Conditional edge: route after escalation check
# ---------------------------------------------------------------------------

def _route_after_escalation(state: WorkflowState) -> str:
    """
    Determine the next node after the Escalation Agent.

    Returns:
        ``"escalation_output"`` if escalation was triggered,
        ``"standard_output"`` otherwise.
    """
    # Route to escalation output when the Escalation Agent flagged the query.
    if state.get("escalated", False):
        return "escalation_output"
    return "standard_output"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    """
    Build and compile the LangGraph StateGraph for the support pipeline.

    Returns:
        A compiled LangGraph graph ready to invoke.
    """
    # Initialise the graph with the typed state schema.
    graph = StateGraph(WorkflowState)

    # ------------------------------------------------------------------
    # Register nodes — each node is a function that accepts and returns
    # a subset of the WorkflowState dict.
    # ------------------------------------------------------------------
    graph.add_node("classify", _node_classify)        # Step 1: intent classification
    graph.add_node("retrieve", _node_retrieve)        # Step 2: semantic search
    graph.add_node("respond", _node_respond)          # Step 3: response generation
    graph.add_node("escalate", _node_escalate)        # Step 4: escalation check
    graph.add_node("standard_output", _node_standard_output)     # Terminal: normal
    graph.add_node("escalation_output", _node_escalation_output) # Terminal: escalated

    # ------------------------------------------------------------------
    # Wire edges — linear pipeline up to escalation, then conditional branch.
    # ------------------------------------------------------------------
    graph.set_entry_point("classify")   # First node in the pipeline

    graph.add_edge("classify", "retrieve")  # Always retrieve after classifying
    graph.add_edge("retrieve", "respond")   # Always generate after retrieving
    graph.add_edge("respond", "escalate")   # Always check escalation after response

    # Conditional edge: route based on the escalated flag in state.
    graph.add_conditional_edges(
        "escalate",
        _route_after_escalation,
        {
            "standard_output": "standard_output",
            "escalation_output": "escalation_output",
        },
    )

    # Both terminal nodes lead to END.
    graph.add_edge("standard_output", END)
    graph.add_edge("escalation_output", END)

    return graph.compile()


# Module-level compiled graph singleton.
# Building the graph is cheap (no I/O); the compiled graph is reused
# across all requests.
_graph = _build_graph()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_pipeline(query: str, session_id: str) -> WorkflowState:
    """
    Run the full multi-agent pipeline for a customer query.

    Synchronous entry-point used by the FastAPI route. The 60-second overall
    pipeline timeout (Requirement 5.6 / 5.7) is enforced via asyncio.

    Args:
        query: The customer's natural-language question.
        session_id: UUID v4 identifier for the current conversation.

    Returns:
        The final WorkflowState after all agents have run. On timeout or
        unhandled exception, returns a state with ``response=FALLBACK_MESSAGE``
        and ``confidence_score=0.0`` (Requirement 5.4).
    """
    # Initialise state with safe defaults for all fields.
    initial_state = _default_state(query=query, session_id=session_id)

    try:
        # Run the compiled graph synchronously using asyncio.
        # asyncio.wait_for enforces the 60-second pipeline timeout.
        final_state = asyncio.run(
            asyncio.wait_for(
                _invoke_graph(initial_state),
                timeout=60.0,
            )
        )
        return final_state

    except asyncio.TimeoutError:
        # Pipeline exceeded 60 seconds — return fallback state (Requirement 5.7).
        logger.error("Pipeline timed out after 60 s for query: %.80r", query)
        fallback = dict(initial_state)
        fallback["response"] = FALLBACK_MESSAGE
        fallback["confidence_score"] = 0.0
        fallback["escalated"] = False
        return WorkflowState(**fallback)

    except Exception as exc:
        # Unexpected top-level error — return fallback state (Requirement 5.3 / 5.4).
        logger.error("Pipeline raised unhandled exception: %s", exc, exc_info=True)
        fallback = dict(initial_state)
        fallback["response"] = FALLBACK_MESSAGE
        fallback["confidence_score"] = 0.0
        fallback["escalated"] = False
        return WorkflowState(**fallback)


async def _invoke_graph(initial_state: WorkflowState) -> WorkflowState:
    """
    Async wrapper around the compiled graph invocation.

    LangGraph's ``invoke`` is synchronous; we wrap it in
    ``asyncio.get_event_loop().run_in_executor`` to make it awaitable
    so that ``asyncio.wait_for`` can cancel it on timeout.

    Args:
        initial_state: Initial workflow state with query and session_id.

    Returns:
        The final WorkflowState after pipeline completion.
    """
    loop = asyncio.get_event_loop()
    # Run the synchronous graph.invoke in a thread pool executor so it
    # doesn't block the event loop and can be cancelled by wait_for.
    result = await loop.run_in_executor(None, _graph.invoke, initial_state)
    return WorkflowState(**result)


def render() -> str:
    """
    Return a Mermaid diagram string representing the workflow graph.

    This is used in the README and for documentation purposes to give
    a visual overview of the pipeline (Requirement 5.5).

    Returns:
        A Mermaid flowchart string starting with ``flowchart TD``.
    """
    # Hand-written Mermaid diagram that matches the compiled graph structure.
    # LangGraph's get_graph().draw_mermaid() is also available but requires
    # optional dependencies; the hand-written version is more portable.
    return """\
flowchart TD
    START([Customer Query]) --> classify[Query Classifier]
    classify --> retrieve[Retrieval Agent]
    retrieve --> respond[Response Agent]
    respond --> escalate[Escalation Agent]
    escalate -->|escalated=true| escalation_output[Escalation Output]
    escalate -->|escalated=false| standard_output[Standard Response Output]
    escalation_output --> END([Final Response])
    standard_output --> END
"""
