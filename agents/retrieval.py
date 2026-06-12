"""
agents/retrieval.py — Retrieval Agent.

Performs semantic similarity search over the ChromaDB knowledge base to find
the most relevant document chunks for the customer's query.

Why semantic search instead of keyword search?
  - Keyword search fails on paraphrasing: "how do I get my money back?" does
    not match "refund policy" literally, but semantically they are very close.
  - SentenceTransformers embeds text into a dense vector space where semantically
    similar sentences cluster together, enabling cosine-similarity retrieval.

Design decisions:
  - Category-filtered search (using metadata.category_hint) is attempted first
    when the classifier returns a non-Other category. This improves precision.
  - If fewer than 3 chunks are returned by the filtered search, we fall back to
    an unfiltered search across all documents (Requirement 2.4).
  - Chunks with similarity ≤ MIN_SIMILARITY_THRESHOLD or exactly 0.0 are excluded
    because they are likely noise (Requirement 2.3).
  - A 5-second async timeout prevents slow ChromaDB calls from blocking the pipeline.

Requirements: 2.1–2.6, 10.5, 12.1–12.3
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.config import settings
from vectorstore.embedder import embed_text
from vectorstore.store import query_chunks

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Number of chunks to retrieve per search.
_TOP_K: int = 5

#: Minimum number of filtered results before falling back to unfiltered search.
_FILTER_FALLBACK_THRESHOLD: int = 3

#: Retrieval timeout in seconds.
_TIMEOUT_SECONDS: float = 5.0


def retrieve_chunks(state: dict[str, Any]) -> dict[str, Any]:
    """
    Retrieve the top-k semantically relevant chunks for the query in state.

    Synchronous LangGraph node entry-point; delegates to the async
    ``_retrieve_async`` implementation.

    Args:
        state: Current workflow state. Must contain ``"query"`` (str) and
            ``"category"`` (str).

    Returns:
        Partial state update dict with:
            - ``retrieved_chunks`` (list[dict]): Up to 5 chunk result dicts.
            - ``no_results`` (bool): True when no chunk met the threshold.
            - ``retrieval_error`` (str | None): Error message on failure.
    """
    query: str = state.get("query", "")
    category: str = state.get("category", "Other")
    chroma_path: str = settings.CHROMA_PERSIST_DIR
    return asyncio.run(_retrieve_async(query, category, chroma_path))


async def _retrieve_async(
    query: str,
    category: str,
    chroma_path: str,
) -> dict[str, Any]:
    """
    Async implementation: embed query, search ChromaDB, filter and return results.

    Args:
        query: Customer query string.
        category: Category assigned by the Query Classifier (e.g. "Refund_Request").
        chroma_path: Path to the ChromaDB persistence directory.

    Returns:
        Partial state update dict (see ``retrieve_chunks`` docstring).
    """
    try:
        result = await asyncio.wait_for(
            _do_retrieval(query, category, chroma_path),
            timeout=_TIMEOUT_SECONDS,
        )
        return result
    except asyncio.TimeoutError:
        # Requirement 2.6: return empty result on timeout.
        logger.warning("Retrieval timed out after %.1f s for query: %.80r", _TIMEOUT_SECONDS, query)
        return {
            "retrieved_chunks": [],
            "no_results": True,
            "retrieval_error": f"Retrieval timeout after {_TIMEOUT_SECONDS}s.",
        }


async def _do_retrieval(
    query: str,
    category: str,
    chroma_path: str,
) -> dict[str, Any]:
    """
    Core retrieval logic: embed → search → filter → return.

    Args:
        query: Customer query text.
        category: Classifier-assigned category for optional metadata filtering.
        chroma_path: ChromaDB persistence directory.

    Returns:
        Partial state update dict.

    Raises:
        RuntimeError: If the embedder fails (Requirement 10.5 — no fallback).
    """
    # ------------------------------------------------------------------
    # Step 1: Embed the query using SentenceTransformers.
    # If embedding fails, we raise immediately — no fallback search is
    # attempted (Requirement 10.5).
    # ------------------------------------------------------------------
    try:
        query_embedding: list[float] = embed_text(query)
    except Exception as exc:
        # Propagate embedder failure — do NOT attempt unembedded search.
        logger.error("Embedder failed during retrieval: %s", exc, exc_info=True)
        raise RuntimeError(f"Embedder failure: {exc}") from exc

    # ------------------------------------------------------------------
    # Step 2: Attempt category-filtered search when category is known.
    # A non-Other category means we know which document type is relevant,
    # so we filter by category_hint to improve precision.
    # ------------------------------------------------------------------
    chunks: list[dict[str, Any]] = []

    if category != "Other":
        # Filter to documents with matching category_hint metadata.
        filter_meta = {"category_hint": category}
        filtered_results = query_chunks(
            embedding=query_embedding,
            n_results=_TOP_K,
            filter_metadata=filter_meta,
            chroma_path=chroma_path,
        )

        # Apply similarity threshold to the filtered results.
        chunks = _apply_threshold(filtered_results)

        # If fewer than 3 chunks pass the threshold after filtering,
        # fall back to an unfiltered search across all documents.
        if len(chunks) < _FILTER_FALLBACK_THRESHOLD:
            logger.debug(
                "Filtered search returned %d chunk(s) (< %d) — falling back to unfiltered.",
                len(chunks),
                _FILTER_FALLBACK_THRESHOLD,
            )
            chunks = []  # Reset; unfiltered search will fill this below.

    # ------------------------------------------------------------------
    # Step 3: Unfiltered search if category is Other OR filtered fallback.
    # ------------------------------------------------------------------
    if not chunks:
        all_results = query_chunks(
            embedding=query_embedding,
            n_results=_TOP_K,
            filter_metadata=None,
            chroma_path=chroma_path,
        )
        chunks = _apply_threshold(all_results)

    # ------------------------------------------------------------------
    # Step 4: Set no_results flag if the result set is empty.
    # ------------------------------------------------------------------
    no_results: bool = len(chunks) == 0
    if no_results:
        logger.info("No chunks met the similarity threshold for query: %.80r", query)

    return {
        "retrieved_chunks": chunks,
        "no_results": no_results,
        "retrieval_error": None,
    }


def _apply_threshold(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Filter out chunks whose similarity score is below the configured threshold
    or is exactly 0.0 (Requirement 2.3).

    Args:
        results: Raw chunk results from ``query_chunks``, each with a
            ``similarity_score`` float field.

    Returns:
        Filtered list containing only chunks above the threshold.
    """
    threshold: float = settings.MIN_SIMILARITY_THRESHOLD
    kept: list[dict[str, Any]] = []

    for chunk in results:
        score: float = chunk.get("similarity_score", 0.0)

        # Exclude exact zeros (Requirement 2.3 special case).
        if score == 0.0:
            continue

        # Exclude chunks below the minimum similarity threshold.
        if score <= threshold:
            continue

        kept.append(chunk)

    return kept
