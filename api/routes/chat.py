"""
api/routes/chat.py — POST /chat endpoint.

Accepts a customer query and optional session ID, runs the full multi-agent
pipeline, persists the conversation turn to SQLite, and returns the result.

Requirements: 7.1, 7.5, 8.1
"""

import uuid
from fastapi import APIRouter, Depends

from api.schemas import ChatRequest, ChatResponse, Citation
from app.database import init_db, save_message
from app.dependencies import get_db_path
from workflows.orchestrator import run_pipeline

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(
    request: ChatRequest,
    db_path: str = Depends(get_db_path),
) -> ChatResponse:
    """
    Process a customer query through the multi-agent pipeline.

    The pipeline runs:
      Query Classifier → Retrieval Agent → Response Agent → Escalation Agent

    The customer message and the AI response are persisted to SQLite for
    conversation history and future context.

    Args:
        request: Validated ChatRequest (query + optional session_id).
        db_path: Injected SQLite path (overridable in tests).

    Returns:
        ChatResponse with the answer, citations, confidence, and escalation info.
    """
    # ------------------------------------------------------------------
    # Step 1: Resolve or generate the session ID (Requirement 7.5).
    # If the caller did not supply one, generate a fresh UUID v4.
    # ------------------------------------------------------------------
    session_id: str = request.session_id or str(uuid.uuid4())

    # Ensure the SQLite table exists (idempotent).
    init_db(db_path)

    # ------------------------------------------------------------------
    # Step 2: Persist the user's message to conversation history.
    # We save it before running the pipeline so it's recorded even if
    # the pipeline fails (Requirement 7.1).
    # ------------------------------------------------------------------
    save_message(
        db_path,
        session_id=session_id,
        role="user",
        content=request.query,
    )

    # ------------------------------------------------------------------
    # Step 3: Run the full multi-agent pipeline.
    # run_pipeline always returns a complete WorkflowState — never raises.
    # ------------------------------------------------------------------
    state = run_pipeline(query=request.query, session_id=session_id)

    # ------------------------------------------------------------------
    # Step 4: Persist the assistant's response to conversation history.
    # ------------------------------------------------------------------
    save_message(
        db_path,
        session_id=session_id,
        role="assistant",
        content=state["response"],
        confidence=state["confidence_score"],
        escalated=state["escalated"],
    )

    # ------------------------------------------------------------------
    # Step 5: Map pipeline citations to the Pydantic Citation schema.
    # ------------------------------------------------------------------
    citations = [
        Citation(
            source_document=c.get("source_document", ""),
            chunk_index=int(c.get("chunk_index", 0)),
            similarity_score=float(c.get("similarity_score", 0.0)),
        )
        for c in state.get("citations", [])
    ]

    return ChatResponse(
        answer=state["response"],
        citations=citations,
        session_id=session_id,
        confidence_score=state["confidence_score"],
        escalated=state["escalated"],
        escalation_reason=state.get("escalation_reason", ""),
        category=state.get("category", "Other"),
    )
