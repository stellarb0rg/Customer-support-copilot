"""
api/routes/ingest.py — POST /ingest endpoint.

Accepts a plain-text .txt file upload and ingests it into the ChromaDB
knowledge base, chunking and embedding the content.

Requirements: 6.1–6.5, 8.1
"""

import os
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from api.schemas import IngestResponse
from app.dependencies import get_chroma_path
from vectorstore.ingestor import ingest_document

router = APIRouter()

# Maximum allowed file size: 10 MB
_MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024


@router.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_file(
    file: UploadFile = File(..., description="A plain-text .txt document to ingest"),
    chroma_path: str = Depends(get_chroma_path),
) -> IngestResponse:
    """
    Ingest a .txt document into the knowledge base.

    The file is split into overlapping 500-token chunks, embedded using
    SentenceTransformers all-MiniLM-L6-v2, and stored in ChromaDB.
    Re-ingesting a file with the same name replaces all previous chunks
    for that file (no duplicates).

    Args:
        file: Uploaded file. Must have a .txt extension.
        chroma_path: Injected ChromaDB path (overridable in tests).

    Returns:
        IngestResponse with the filename and number of chunks stored.

    Raises:
        HTTPException 422: If the file is not a .txt file or exceeds 10 MB.
        HTTPException 503: If the embedder or ChromaDB is unavailable.
    """
    filename: str = file.filename or "upload.txt"

    # ------------------------------------------------------------------
    # Validate file extension (Requirement 6.4).
    # Reject non-.txt files with a 422 before reading any content.
    # ------------------------------------------------------------------
    _, ext = os.path.splitext(filename.lower())
    if ext != ".txt":
        raise HTTPException(
            status_code=422,
            detail={"error": f"Only .txt files are supported. Got: {ext or '(no extension)'}"},
        )

    # ------------------------------------------------------------------
    # Read the file content and validate file size (≤ 10 MB).
    # ------------------------------------------------------------------
    content_bytes: bytes = await file.read()
    if len(content_bytes) > _MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=422,
            detail={
                "error": (
                    f"File size {len(content_bytes):,} bytes exceeds the "
                    f"maximum allowed size of {_MAX_FILE_SIZE_BYTES:,} bytes (10 MB)."
                )
            },
        )

    text: str = content_bytes.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Run the ingestion pipeline (Requirement 6.1–6.3).
    # Any RuntimeError from the embedder or ChromaDB is converted to 503.
    # ------------------------------------------------------------------
    try:
        result = ingest_document(filename=filename, text=text, chroma_path=chroma_path)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "Knowledge base service unavailable"},
        ) from exc

    return IngestResponse(
        filename=result["filename"],
        chunk_count=result["chunk_count"],
    )
