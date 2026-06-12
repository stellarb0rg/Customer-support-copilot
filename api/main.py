"""
api/main.py — FastAPI application factory and startup events.

Creates the FastAPI app, registers all routers, adds a global exception handler
to prevent stack traces leaking to clients, and auto-ingests the five sample
knowledge base documents on first startup.

Requirements: 6.6, 8.3, 8.4
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import init_db
from vectorstore.store import get_all_ids_by_filename
from vectorstore.ingestor import ingest_document
from api.routes import health, ingest, history, chat

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sample documents to auto-ingest on startup (Requirement 6.6)
# ---------------------------------------------------------------------------

#: Directory containing the pre-loaded knowledge base documents.
_DOCS_DIR: Path = Path(__file__).parent.parent / "docs"

#: The five required sample documents.
_SAMPLE_DOCS: list[str] = [
    "refund_policy.txt",
    "shipping_policy.txt",
    "product_catalog.txt",
    "account_management_guide.txt",
    "technical_troubleshooting_guide.txt",
]


def _auto_ingest_sample_docs() -> None:
    """
    Ingest each of the five sample documents if not already in ChromaDB.

    Called during application startup. Documents that already have chunks in
    the vector store are skipped to avoid re-embedding on every restart
    (Requirement 6.6).
    """
    chroma_path: str = settings.CHROMA_PERSIST_DIR

    for filename in _SAMPLE_DOCS:
        doc_path: Path = _DOCS_DIR / filename

        # Skip if the doc file doesn't exist on disk.
        if not doc_path.exists():
            logger.warning("Sample document not found: %s", doc_path)
            continue

        # Check whether chunks already exist in ChromaDB for this filename.
        existing_ids = get_all_ids_by_filename(filename, chroma_path=chroma_path)
        if existing_ids:
            logger.info(
                "Skipping auto-ingest for %r — %d chunk(s) already present.",
                filename,
                len(existing_ids),
            )
            continue

        # Read and ingest the document.
        try:
            text: str = doc_path.read_text(encoding="utf-8")
            result = ingest_document(filename=filename, text=text, chroma_path=chroma_path)
            logger.info(
                "Auto-ingested %r → %d chunk(s).",
                filename,
                result["chunk_count"],
            )
        except Exception as exc:
            logger.error("Failed to auto-ingest %r: %s", filename, exc, exc_info=True)


# ---------------------------------------------------------------------------
# Lifespan context manager (startup + shutdown hooks)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Run startup tasks before the API begins serving requests.

    Using the modern lifespan pattern (instead of @app.on_event) as
    recommended by FastAPI for Python 3.11+.
    """
    # Initialise the SQLite conversation history table.
    logger.info("Initialising SQLite database at %s", settings.SQLITE_DB_PATH)
    init_db(settings.SQLITE_DB_PATH)

    # Auto-ingest the sample knowledge base documents.
    logger.info("Running auto-ingestion of sample documents from %s", _DOCS_DIR)
    _auto_ingest_sample_docs()

    logger.info("AI Customer Support Copilot API ready (version=%s).", settings.APP_VERSION)

    yield  # Application is running — serve requests.

    # (Shutdown logic would go here if needed.)
    logger.info("API shutting down.")


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        A fully configured FastAPI instance with all routers registered.
    """
    app = FastAPI(
        title="AI Customer Support Copilot",
        description=(
            "Multi-agent RAG-powered customer support assistant. "
            "Classifies queries, retrieves relevant documents, generates "
            "grounded responses, and escalates when needed."
        ),
        version=settings.APP_VERSION,
        # OpenAPI documentation available at /docs (Requirement 8.4).
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Register routers — each module owns one set of related endpoints.
    # ------------------------------------------------------------------
    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(history.router)
    app.include_router(chat.router)

    # ------------------------------------------------------------------
    # Global exception handler: catch all unhandled 500-level errors and
    # return a safe JSON response without exposing the stack trace
    # (Requirement 8.3).
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """
        Catch all unhandled exceptions and return a generic 500 error.

        Stack traces are logged server-side but never sent to the client,
        preventing information leakage.
        """
        logger.error(
            "Unhandled exception for %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={"error": "An unexpected error occurred"},
        )

    return app


# ---------------------------------------------------------------------------
# Module-level app instance (imported by uvicorn / tests)
# ---------------------------------------------------------------------------

app: FastAPI = create_app()
