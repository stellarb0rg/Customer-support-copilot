"""
api/routes/history.py — GET /history/{session_id} endpoint.

Returns the full ordered conversation history for a session.

Requirements: 7.2, 7.4, 8.1
"""

from fastapi import APIRouter, Depends, HTTPException
from api.schemas import HistoryResponse, MessageRecord
from app.database import get_history, init_db
from app.dependencies import get_db_path

router = APIRouter()


@router.get(
    "/history/{session_id}",
    response_model=HistoryResponse,
    tags=["History"],
)
def get_conversation_history(
    session_id: str,
    db_path: str = Depends(get_db_path),
) -> HistoryResponse:
    """
    Return all messages for a given session in ascending chronological order.

    Args:
        session_id: The UUID v4 conversation identifier from the URL path.
        db_path: Injected SQLite database path (overridable in tests).

    Returns:
        HistoryResponse with the ordered list of messages.

    Raises:
        HTTPException 404: When the session_id has no messages in the database.
    """
    # Ensure the database table exists (idempotent).
    init_db(db_path)

    # Retrieve all messages for this session ordered by timestamp ASC.
    messages = get_history(db_path, session_id=session_id)

    # Return 404 when the session ID is not found (Requirement 8.1).
    if not messages:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Session {session_id!r} not found"},
        )

    # Map raw dicts to Pydantic MessageRecord models.
    records = [
        MessageRecord(
            role=msg["role"],
            content=msg["content"],
            timestamp=msg["timestamp"],
        )
        for msg in messages
    ]

    return HistoryResponse(session_id=session_id, messages=records)
