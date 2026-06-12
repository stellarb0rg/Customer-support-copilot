"""
tests/test_store.py — Unit and property-based tests for vectorstore/store.py

Covers:
- get_collection: returns a Collection, logs WARNING when empty
- add_chunks: inserts chunks, skips empty list
- delete_by_filename: removes matching chunks, silent on no-match
- query_chunks: returns ranked results with similarity_score; returns [] on error
- get_all_ids_by_filename: returns correct IDs for a filename

Property 13: Reingest of same filename produces no duplicate chunks.

Feature: ai-customer-support-copilot, Property 13: Reingest deduplication
"""

from __future__ import annotations

import logging
import tempfile
import os
from typing import Generator

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

# ---------------------------------------------------------------------------
# Hypothesis profile
# ---------------------------------------------------------------------------

settings.register_profile(
    "ci",
    max_examples=50,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,
)
settings.load_profile("ci")


# ---------------------------------------------------------------------------
# Helpers — fake embeddings (384-dim unit vectors)
# ---------------------------------------------------------------------------

def _fake_embedding(seed: float = 0.1) -> list[float]:
    """Return a 384-dimensional vector populated with a constant value."""
    # Not a true unit vector, but ChromaDB accepts any float list.
    return [seed] * 384


def _make_chunk(
    chunk_id: str,
    document: str = "sample text",
    filename: str = "refund_policy.txt",
    chunk_index: int = 0,
    seed: float = 0.1,
) -> dict:
    """Build a minimal chunk dict compatible with add_chunks()."""
    return {
        "id": chunk_id,
        "document": document,
        "embedding": _fake_embedding(seed),
        "metadata": {
            "source_document": filename,
            "chunk_index": chunk_index,
            "category_hint": "Refund_Request",
            "token_count": len(document.split()),
        },
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_chroma_path() -> Generator[str, None, None]:
    """Provide a temporary directory for an isolated ChromaDB instance."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield tmp_dir


# ---------------------------------------------------------------------------
# Tests — get_collection
# ---------------------------------------------------------------------------

class TestGetCollection:
    """Tests for get_collection()."""

    def test_returns_collection(self, tmp_chroma_path: str):
        """get_collection must return a chromadb.Collection instance."""
        import chromadb
        from vectorstore.store import get_collection

        col = get_collection(chroma_path=tmp_chroma_path)
        assert isinstance(col, chromadb.Collection)

    def test_collection_name(self, tmp_chroma_path: str):
        """The returned collection must be named 'support_kb'."""
        from vectorstore.store import get_collection

        col = get_collection(chroma_path=tmp_chroma_path)
        assert col.name == "support_kb"

    def test_logs_warning_when_empty(self, tmp_chroma_path: str, caplog):
        """get_collection must emit a WARNING when the collection has zero docs."""
        from vectorstore.store import get_collection

        with caplog.at_level(logging.WARNING, logger="vectorstore.store"):
            get_collection(chroma_path=tmp_chroma_path)

        assert any("zero documents" in record.message for record in caplog.records), (
            "Expected a WARNING about zero documents for an empty collection"
        )

    def test_no_warning_after_insert(self, tmp_chroma_path: str, caplog):
        """No zero-document warning should appear after chunks are inserted."""
        from vectorstore.store import add_chunks, get_collection

        add_chunks(
            [_make_chunk("chunk_0")],
            chroma_path=tmp_chroma_path,
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="vectorstore.store"):
            get_collection(chroma_path=tmp_chroma_path)

        zero_doc_warnings = [
            r for r in caplog.records if "zero documents" in r.message
        ]
        assert zero_doc_warnings == [], (
            "Should not warn about zero documents when collection is non-empty"
        )

    def test_get_or_create_idempotent(self, tmp_chroma_path: str):
        """Calling get_collection twice on the same path must not raise."""
        from vectorstore.store import get_collection

        col1 = get_collection(chroma_path=tmp_chroma_path)
        col2 = get_collection(chroma_path=tmp_chroma_path)
        assert col1.name == col2.name == "support_kb"


# ---------------------------------------------------------------------------
# Tests — add_chunks
# ---------------------------------------------------------------------------

class TestAddChunks:
    """Tests for add_chunks()."""

    def test_add_single_chunk(self, tmp_chroma_path: str):
        """Adding one chunk should result in collection.count() == 1."""
        from vectorstore.store import add_chunks, get_collection

        add_chunks([_make_chunk("c1")], chroma_path=tmp_chroma_path)
        col = get_collection(chroma_path=tmp_chroma_path)
        assert col.count() == 1

    def test_add_multiple_chunks(self, tmp_chroma_path: str):
        """Adding N chunks should result in collection.count() == N."""
        from vectorstore.store import add_chunks, get_collection

        chunks = [_make_chunk(f"c{i}", chunk_index=i) for i in range(5)]
        add_chunks(chunks, chroma_path=tmp_chroma_path)
        col = get_collection(chroma_path=tmp_chroma_path)
        assert col.count() == 5

    def test_add_empty_list_is_noop(self, tmp_chroma_path: str):
        """add_chunks([]) must not raise and must leave the collection empty."""
        from vectorstore.store import add_chunks, get_collection

        add_chunks([], chroma_path=tmp_chroma_path)
        col = get_collection(chroma_path=tmp_chroma_path)
        assert col.count() == 0

    def test_metadata_is_stored(self, tmp_chroma_path: str):
        """The metadata stored in ChromaDB must match what was passed in."""
        from vectorstore.store import add_chunks, get_collection

        chunk = _make_chunk("meta_test", filename="shipping_policy.txt", chunk_index=3)
        add_chunks([chunk], chroma_path=tmp_chroma_path)

        col = get_collection(chroma_path=tmp_chroma_path)
        result = col.get(ids=["meta_test"])
        stored_meta = result["metadatas"][0]
        assert stored_meta["source_document"] == "shipping_policy.txt"
        assert stored_meta["chunk_index"] == 3


# ---------------------------------------------------------------------------
# Tests — delete_by_filename
# ---------------------------------------------------------------------------

class TestDeleteByFilename:
    """Tests for delete_by_filename()."""

    def test_deletes_matching_chunks(self, tmp_chroma_path: str):
        """All chunks for a filename must be removed after delete_by_filename."""
        from vectorstore.store import add_chunks, delete_by_filename, get_collection

        chunks = [
            _make_chunk("r0", filename="refund_policy.txt", chunk_index=0),
            _make_chunk("r1", filename="refund_policy.txt", chunk_index=1),
        ]
        add_chunks(chunks, chroma_path=tmp_chroma_path)
        delete_by_filename("refund_policy.txt", chroma_path=tmp_chroma_path)

        col = get_collection(chroma_path=tmp_chroma_path)
        assert col.count() == 0

    def test_does_not_delete_other_filenames(self, tmp_chroma_path: str):
        """delete_by_filename must only remove chunks for the specified file."""
        from vectorstore.store import add_chunks, delete_by_filename, get_collection

        add_chunks([_make_chunk("r0", filename="refund_policy.txt")], chroma_path=tmp_chroma_path)
        add_chunks([_make_chunk("s0", filename="shipping_policy.txt", seed=0.2)], chroma_path=tmp_chroma_path)

        delete_by_filename("refund_policy.txt", chroma_path=tmp_chroma_path)

        col = get_collection(chroma_path=tmp_chroma_path)
        assert col.count() == 1  # shipping chunk must still be present

    def test_silent_on_no_match(self, tmp_chroma_path: str):
        """delete_by_filename must not raise when filename is not present."""
        from vectorstore.store import delete_by_filename

        # Should not raise even though no documents exist
        delete_by_filename("nonexistent_file.txt", chroma_path=tmp_chroma_path)

    def test_silent_on_empty_collection(self, tmp_chroma_path: str):
        """delete_by_filename must not raise on a completely empty collection."""
        from vectorstore.store import delete_by_filename

        delete_by_filename("refund_policy.txt", chroma_path=tmp_chroma_path)


# ---------------------------------------------------------------------------
# Tests — query_chunks
# ---------------------------------------------------------------------------

class TestQueryChunks:
    """Tests for query_chunks()."""

    def test_returns_list(self, tmp_chroma_path: str):
        """query_chunks must always return a list."""
        from vectorstore.store import query_chunks

        result = query_chunks(_fake_embedding(), chroma_path=tmp_chroma_path)
        assert isinstance(result, list)

    def test_empty_collection_returns_empty_list(self, tmp_chroma_path: str):
        """query_chunks on an empty collection must return []."""
        from vectorstore.store import query_chunks

        result = query_chunks(_fake_embedding(), chroma_path=tmp_chroma_path)
        assert result == []

    def test_result_count_bounded_by_n_results(self, tmp_chroma_path: str):
        """query_chunks must return at most n_results items."""
        from vectorstore.store import add_chunks, query_chunks

        chunks = [_make_chunk(f"c{i}", chunk_index=i, seed=i * 0.01 + 0.01) for i in range(10)]
        add_chunks(chunks, chroma_path=tmp_chroma_path)

        result = query_chunks(_fake_embedding(), n_results=3, chroma_path=tmp_chroma_path)
        assert len(result) <= 3

    def test_result_count_bounded_by_collection_size(self, tmp_chroma_path: str):
        """query_chunks with n_results > collection size must not raise."""
        from vectorstore.store import add_chunks, query_chunks

        add_chunks([_make_chunk("only_one")], chroma_path=tmp_chroma_path)
        # Requesting 5 results from a 1-item collection must not raise
        result = query_chunks(_fake_embedding(), n_results=5, chroma_path=tmp_chroma_path)
        assert len(result) == 1

    def test_result_shape(self, tmp_chroma_path: str):
        """Each result dict must contain id, document, metadata, similarity_score."""
        from vectorstore.store import add_chunks, query_chunks

        add_chunks([_make_chunk("shape_test", document="hello world")], chroma_path=tmp_chroma_path)
        results = query_chunks(_fake_embedding(), n_results=1, chroma_path=tmp_chroma_path)

        assert len(results) == 1
        item = results[0]
        assert "id" in item
        assert "document" in item
        assert "metadata" in item
        assert "similarity_score" in item

    def test_similarity_score_is_float_in_range(self, tmp_chroma_path: str):
        """
        similarity_score must be a float approximately in [0, 1].

        ChromaDB's HNSW cosine distance computation can introduce tiny
        floating-point rounding noise (e.g. 1.0000029...), so we allow a
        small epsilon above 1.0 rather than requiring strict <= 1.0.
        """
        from vectorstore.store import add_chunks, query_chunks

        add_chunks([_make_chunk("score_test")], chroma_path=tmp_chroma_path)
        results = query_chunks(_fake_embedding(), n_results=1, chroma_path=tmp_chroma_path)

        score = results[0]["similarity_score"]
        assert isinstance(score, float)
        # Allow a tiny epsilon for floating-point noise from HNSW distance computation.
        assert score <= 1.0 + 1e-5, f"similarity_score {score} is unreasonably large"
        assert score >= -1e-5, f"similarity_score {score} is unreasonably small"

    def test_filter_metadata_restricts_results(self, tmp_chroma_path: str):
        """When filter_metadata is provided, results must match the where clause."""
        from vectorstore.store import add_chunks, query_chunks

        chunks = [
            _make_chunk("refund_c0", filename="refund_policy.txt", chunk_index=0, seed=0.1),
            _make_chunk("shipping_c0", filename="shipping_policy.txt", chunk_index=0, seed=0.2),
        ]
        add_chunks(chunks, chroma_path=tmp_chroma_path)

        results = query_chunks(
            _fake_embedding(),
            n_results=5,
            filter_metadata={"source_document": "refund_policy.txt"},
            chroma_path=tmp_chroma_path,
        )

        assert all(r["metadata"]["source_document"] == "refund_policy.txt" for r in results), (
            "Filtered query must only return chunks matching the where clause"
        )

    def test_returns_empty_list_on_exception(self, tmp_chroma_path: str, monkeypatch):
        """query_chunks must return [] and not raise when ChromaDB throws."""
        from vectorstore import store as store_module

        original_get = store_module.get_collection

        def boom(*args, **kwargs):
            raise RuntimeError("Simulated ChromaDB failure")

        monkeypatch.setattr(store_module, "get_collection", boom)

        result = store_module.query_chunks(_fake_embedding(), chroma_path=tmp_chroma_path)
        assert result == []


# ---------------------------------------------------------------------------
# Tests — get_all_ids_by_filename
# ---------------------------------------------------------------------------

class TestGetAllIdsByFilename:
    """Tests for get_all_ids_by_filename()."""

    def test_returns_correct_ids(self, tmp_chroma_path: str):
        """Must return exactly the IDs belonging to the requested filename."""
        from vectorstore.store import add_chunks, get_all_ids_by_filename

        chunks = [
            _make_chunk("r0", filename="refund_policy.txt", chunk_index=0),
            _make_chunk("r1", filename="refund_policy.txt", chunk_index=1),
            _make_chunk("s0", filename="shipping_policy.txt", chunk_index=0, seed=0.2),
        ]
        add_chunks(chunks, chroma_path=tmp_chroma_path)

        ids = get_all_ids_by_filename("refund_policy.txt", chroma_path=tmp_chroma_path)
        assert sorted(ids) == ["r0", "r1"]

    def test_returns_empty_list_for_unknown_filename(self, tmp_chroma_path: str):
        """Must return an empty list when no chunks match the filename."""
        from vectorstore.store import get_all_ids_by_filename

        ids = get_all_ids_by_filename("nonexistent.txt", chroma_path=tmp_chroma_path)
        assert ids == []

    def test_returns_list_type(self, tmp_chroma_path: str):
        """Return type must always be list."""
        from vectorstore.store import get_all_ids_by_filename

        result = get_all_ids_by_filename("any.txt", chroma_path=tmp_chroma_path)
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Property-based tests — Property 13: Reingest deduplication
# ---------------------------------------------------------------------------

class TestReIngestDeduplication:
    """
    Property 13: Reingest of same filename produces no duplicate chunks.

    For any document filename that is ingested twice (with potentially different
    content), the Vector Store SHALL contain exactly the chunks from the second
    ingestion for that filename — no chunks from the first ingestion SHALL remain.

    **Validates: Requirements 6.3**
    # Feature: ai-customer-support-copilot, Property 13: Reingest deduplication
    """

    @given(
        first_content=st.lists(
            st.text(min_size=1, max_size=200),
            min_size=1,
            max_size=5,
        ),
        second_content=st.lists(
            st.text(min_size=1, max_size=200),
            min_size=1,
            max_size=5,
        ),
    )
    @settings(
        max_examples=50,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,
    )
    def test_reingest_no_duplicates(
        self,
        first_content: list[str],
        second_content: list[str],
    ):
        """
        Property 13 — After two ingestions of the same filename, the collection
        must contain exactly the chunks from the second ingestion.

        **Validates: Requirements 6.3**
        """
        from vectorstore.store import add_chunks, delete_by_filename, get_all_ids_by_filename

        with tempfile.TemporaryDirectory() as tmp_dir:
            filename = "refund_policy.txt"

            # --- First ingestion ---
            first_chunks = [
                _make_chunk(
                    f"first_{i}",
                    document=text,
                    filename=filename,
                    chunk_index=i,
                    seed=0.01 * (i + 1),
                )
                for i, text in enumerate(first_content)
            ]
            add_chunks(first_chunks, chroma_path=tmp_dir)

            # --- Simulate re-ingestion: delete old, insert new ---
            delete_by_filename(filename, chroma_path=tmp_dir)

            second_chunks = [
                _make_chunk(
                    f"second_{i}",
                    document=text,
                    filename=filename,
                    chunk_index=i,
                    seed=0.01 * (i + 1) + 0.5,
                )
                for i, text in enumerate(second_content)
            ]
            add_chunks(second_chunks, chroma_path=tmp_dir)

            # --- Verify: only second-ingestion IDs are present ---
            stored_ids = get_all_ids_by_filename(filename, chroma_path=tmp_dir)
            expected_ids = sorted(f"second_{i}" for i in range(len(second_content)))

            assert sorted(stored_ids) == expected_ids, (
                f"After reingest, expected IDs {expected_ids}, "
                f"but got {sorted(stored_ids)}.  "
                "Chunks from the first ingestion must not remain."
            )
