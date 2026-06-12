"""
vectorstore/store.py — ChromaDB client and CRUD helpers for the support knowledge base.

Provides a thin, functional interface over a single persistent ChromaDB collection
named ``"support_kb"``.  All functions accept an optional ``chroma_path`` parameter
so tests can inject a temporary directory instead of using the production path.

Public API::

    from vectorstore.store import (
        get_collection,
        add_chunks,
        delete_by_filename,
        query_chunks,
        get_all_ids_by_filename,
    )

Document-to-category mapping (for reference):
    refund_policy.txt               → Refund_Request
    shipping_policy.txt             → Shipping_Question
    product_catalog.txt             → Product_Information
    account_management_guide.txt    → Account_Issue
    technical_troubleshooting_guide.txt → Technical_Issue
"""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb import Collection
from chromadb.config import Settings as ChromaSettings

from app.config import settings

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: The single ChromaDB collection used by this application.
_COLLECTION_NAME: str = "support_kb"

#: ChromaDB metadata key for the cosine distance function.
#: Using cosine distance so that similarity = 1 - distance is in [0, 1].
_COSINE_DISTANCE: dict[str, str] = {"hnsw:space": "cosine"}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_client(chroma_path: str) -> chromadb.PersistentClient:
    """
    Create a ChromaDB PersistentClient pointed at ``chroma_path``.

    The ``anonymized_telemetry`` setting is disabled so the application does
    not make outbound telemetry requests.

    Args:
        chroma_path: File-system path where ChromaDB will persist its index.

    Returns:
        A configured :class:`chromadb.PersistentClient` instance.
    """
    return chromadb.PersistentClient(
        path=chroma_path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_collection(
    chroma_path: str = settings.CHROMA_PERSIST_DIR,
) -> Collection:
    """
    Return the persistent ``"support_kb"`` ChromaDB collection.

    The collection is created if it does not yet exist (get-or-create semantics).
    Cosine similarity distance is configured so that ``similarity = 1 - distance``
    falls naturally in the range [0, 1].

    A WARNING is logged when the collection contains zero documents, signalling
    that the knowledge base has not been populated yet.

    Args:
        chroma_path: File-system path for ChromaDB persistence.
            Defaults to :attr:`app.config.Settings.CHROMA_PERSIST_DIR`.

    Returns:
        The ``"support_kb"`` :class:`chromadb.Collection` instance, ready for
        reads and writes.
    """
    client = _get_client(chroma_path)

    # get_or_create_collection is idempotent: returns the existing collection
    # when it already exists, or creates a new one on first call.
    collection = client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata=_COSINE_DISTANCE,
    )

    # Warn operators when the knowledge base is empty so they know ingestion
    # is required before queries can return meaningful results.
    if collection.count() == 0:
        logger.warning(
            "ChromaDB collection '%s' contains zero documents. "
            "Run document ingestion before serving queries.",
            _COLLECTION_NAME,
        )

    return collection


def add_chunks(
    chunks: list[dict[str, Any]],
    chroma_path: str = settings.CHROMA_PERSIST_DIR,
) -> None:
    """
    Insert a batch of document chunks into the ``"support_kb"`` collection.

    Each chunk dict must contain the following keys:

    - ``id`` (str): Unique chunk identifier, e.g. ``"refund_policy_chunk_0"``.
    - ``document`` (str): Raw text content of the chunk.
    - ``embedding`` (list[float]): 384-dimensional embedding vector.
    - ``metadata`` (dict): Arbitrary metadata; must include ``"source_document"``
      and ``"chunk_index"`` for the retrieval pipeline to function correctly.

    Args:
        chunks: List of chunk dicts as described above.  May be empty, in which
            case this function returns immediately without calling ChromaDB.
        chroma_path: File-system path for ChromaDB persistence.
            Defaults to :attr:`app.config.Settings.CHROMA_PERSIST_DIR`.

    Returns:
        None
    """
    # Short-circuit for empty input — nothing to insert.
    if not chunks:
        return

    collection = get_collection(chroma_path)

    # Unpack the list[dict] into the parallel lists ChromaDB expects.
    ids: list[str] = [chunk["id"] for chunk in chunks]
    documents: list[str] = [chunk["document"] for chunk in chunks]
    embeddings: list[list[float]] = [chunk["embedding"] for chunk in chunks]
    metadatas: list[dict] = [chunk["metadata"] for chunk in chunks]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    logger.debug(
        "Added %d chunk(s) to collection '%s'.",
        len(chunks),
        _COLLECTION_NAME,
    )


def delete_by_filename(
    filename: str,
    chroma_path: str = settings.CHROMA_PERSIST_DIR,
) -> None:
    """
    Delete all chunks belonging to ``filename`` from the collection.

    Chunks are identified by the ``source_document`` key in their metadata.
    If no documents are found for the given filename, the function returns
    silently without raising an error.

    The implementation follows a query-then-delete pattern because ChromaDB's
    ``delete()`` method requires explicit IDs rather than a metadata filter alone.

    Args:
        filename: The value of the ``source_document`` metadata field to match,
            e.g. ``"refund_policy.txt"``.
        chroma_path: File-system path for ChromaDB persistence.
            Defaults to :attr:`app.config.Settings.CHROMA_PERSIST_DIR`.

    Returns:
        None
    """
    collection = get_collection(chroma_path)

    # Retrieve only the IDs (no documents or embeddings needed) for all chunks
    # whose metadata.source_document matches the given filename.
    results = collection.get(
        where={"source_document": filename},
        include=[],  # fetch IDs only — avoids transferring document data
    )

    ids_to_delete: list[str] = results.get("ids", [])

    # Nothing to delete — return silently as specified.
    if not ids_to_delete:
        logger.debug(
            "No chunks found for filename '%s' in collection '%s'; nothing to delete.",
            filename,
            _COLLECTION_NAME,
        )
        return

    collection.delete(ids=ids_to_delete)

    logger.debug(
        "Deleted %d chunk(s) for filename '%s' from collection '%s'.",
        len(ids_to_delete),
        filename,
        _COLLECTION_NAME,
    )


def query_chunks(
    embedding: list[float],
    n_results: int = 5,
    filter_metadata: dict[str, Any] | None = None,
    chroma_path: str = settings.CHROMA_PERSIST_DIR,
) -> list[dict[str, Any]]:
    """
    Perform a semantic nearest-neighbour search over the collection.

    ChromaDB returns cosine *distances* (lower = more similar).  This function
    converts each distance to a similarity score using::

        similarity = 1 - distance

    so callers receive values in [0, 1] where 1.0 is a perfect match.

    Any ChromaDB exception is caught, logged, and an empty list is returned so
    the calling pipeline can degrade gracefully rather than crash.

    Args:
        embedding: 384-dimensional query vector produced by the embedder.
        n_results: Maximum number of results to return.  Defaults to 5.
        filter_metadata: Optional ChromaDB ``where`` filter dict, e.g.
            ``{"category_hint": "Refund_Request"}``.  When provided it is
            passed directly as the ``where`` parameter to ``collection.query()``.
        chroma_path: File-system path for ChromaDB persistence.
            Defaults to :attr:`app.config.Settings.CHROMA_PERSIST_DIR`.

    Returns:
        A list of result dicts (at most ``n_results`` items), each containing:

        - ``id`` (str): The chunk's unique identifier.
        - ``document`` (str): The chunk's raw text content.
        - ``metadata`` (dict): The chunk's metadata (source_document, chunk_index, …).
        - ``similarity_score`` (float): Cosine similarity in [0, 1].

        Returns an empty list if the collection is empty, if no results are
        found, or if any ChromaDB exception occurs.
    """
    try:
        collection = get_collection(chroma_path)

        # ChromaDB raises when n_results exceeds the number of stored documents.
        # Clamp n_results to the collection size to prevent this.
        count = collection.count()
        if count == 0:
            # Collection is empty — return early (warning already logged by get_collection).
            return []

        # Clamp requested results to the number of available documents.
        effective_n = min(n_results, count)

        # Build the query keyword arguments; only include `where` when a filter
        # is actually provided to avoid ChromaDB rejecting an empty filter dict.
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": effective_n,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            query_kwargs["where"] = filter_metadata

        raw = collection.query(**query_kwargs)

        # ChromaDB wraps each result list in an outer list (one per query vector).
        # We always send exactly one query vector, so we index [0] to unwrap.
        ids: list[str] = raw.get("ids", [[]])[0]
        documents: list[str] = raw.get("documents", [[]])[0]
        metadatas: list[dict] = raw.get("metadatas", [[]])[0]
        distances: list[float] = raw.get("distances", [[]])[0]

        # Convert distances → similarity scores and package into result dicts.
        results: list[dict[str, Any]] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            results.append(
                {
                    "id": chunk_id,
                    "document": document,
                    "metadata": metadata,
                    # Cosine distance is in [0, 2]; similarity maps to [−1, 1].
                    # For well-formed unit vectors (as produced by all-MiniLM-L6-v2)
                    # cosine distance is in [0, 1] and similarity in [0, 1].
                    "similarity_score": 1.0 - distance,
                }
            )

        return results

    except Exception as exc:
        # Log the error and return an empty list so the pipeline can degrade
        # gracefully (escalation agent will handle no_results = True downstream).
        logger.error(
            "ChromaDB query failed (n_results=%d, filter=%r): %s",
            n_results,
            filter_metadata,
            exc,
            exc_info=True,
        )
        return []


def get_all_ids_by_filename(
    filename: str,
    chroma_path: str = settings.CHROMA_PERSIST_DIR,
) -> list[str]:
    """
    Return all chunk IDs whose ``source_document`` metadata matches ``filename``.

    This is used by the ingestion pipeline to check whether a document has
    already been ingested (and how many chunks it produced) before deciding
    whether to re-ingest.

    Args:
        filename: The value of the ``source_document`` metadata field to match,
            e.g. ``"shipping_policy.txt"``.
        chroma_path: File-system path for ChromaDB persistence.
            Defaults to :attr:`app.config.Settings.CHROMA_PERSIST_DIR`.

    Returns:
        A (possibly empty) list of chunk ID strings belonging to ``filename``.
    """
    collection = get_collection(chroma_path)

    results = collection.get(
        where={"source_document": filename},
        include=[],  # fetch IDs only
    )

    return results.get("ids", [])
