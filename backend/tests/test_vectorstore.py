"""Tests for VectorStoreService (persistent ChromaDB integration).

Tests persistence across service recreation, batch upserts, deterministic-ID replacement,
document-scoped deletion, unindexed document deletion, and input validation.
All tests use temporary directories via tmp_path to prevent modifying real application data.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from app.rag.vectorstore import (
    CollectionInitializationError,
    VectorPersistenceError,
    VectorStoreService,
    VectorValidationError,
)


def _make_sample_vector(dim: int = 384, fill_val: float = 0.05) -> list[float]:
    """Helper generating a valid unit-ish float vector."""
    return [fill_val] * dim


@pytest.fixture
def temp_vector_store(tmp_path: Path) -> VectorStoreService:
    """Fixture providing a VectorStoreService bound to an isolated temporary directory."""
    chroma_dir = tmp_path / "chroma"
    return VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_campusiq_chunks",
        dimension=384,
    )


def test_vectorstore_initialization(temp_vector_store):
    """Verify that VectorStoreService initializes the persistent collection and directory."""
    assert temp_vector_store.count() == 0
    assert temp_vector_store.persist_dir.exists()


def test_upsert_and_retrieve_document_chunk_ids(temp_vector_store):
    """Verify upserting vectors with deterministic IDs and retrieving IDs by document_id."""
    chunk_ids = ["doc1_p1_c0", "doc1_p1_c1", "doc1_p2_c2"]
    embeddings = [_make_sample_vector(384, 0.1), _make_sample_vector(384, 0.2), _make_sample_vector(384, 0.3)]
    documents = ["Text page 1 chunk 0", "Text page 1 chunk 1", "Text page 2 chunk 2"]
    metadatas = [
        {"document_id": "doc1", "document_name": "os.pdf", "page_number": 1, "chunk_index": 0},
        {"document_id": "doc1", "document_name": "os.pdf", "page_number": 1, "chunk_index": 1},
        {"document_id": "doc1", "document_name": "os.pdf", "page_number": 2, "chunk_index": 2},
    ]

    temp_vector_store.upsert_vectors(chunk_ids, embeddings, documents, metadatas)

    assert temp_vector_store.count() == 3
    retrieved_ids = temp_vector_store.get_document_chunk_ids("doc1")
    assert set(retrieved_ids) == set(chunk_ids)


def test_deterministic_id_replacement(temp_vector_store):
    """Verify that re-upserting records with the same deterministic chunk IDs updates records without duplicating."""
    chunk_ids = ["doc1_p1_c0"]
    embeddings_v1 = [_make_sample_vector(384, 0.1)]
    documents_v1 = ["Initial version"]
    metadatas_v1 = [{"document_id": "doc1", "version": 1}]

    temp_vector_store.upsert_vectors(chunk_ids, embeddings_v1, documents_v1, metadatas_v1)
    assert temp_vector_store.count() == 1

    # Re-upsert identical chunk ID with updated content
    embeddings_v2 = [_make_sample_vector(384, 0.9)]
    documents_v2 = ["Updated version"]
    metadatas_v2 = [{"document_id": "doc1", "version": 2}]

    temp_vector_store.upsert_vectors(chunk_ids, embeddings_v2, documents_v2, metadatas_v2)

    # Total count must remain 1
    assert temp_vector_store.count() == 1
    assert temp_vector_store.get_document_chunk_ids("doc1") == ["doc1_p1_c0"]


def test_persistence_across_service_recreation(tmp_path):
    """Verify that data persists on disk and is available when a new VectorStoreService is instantiated."""
    chroma_dir = tmp_path / "persistent_chroma"

    # 1. First instance writes data
    service1 = VectorStoreService(persist_dir=chroma_dir, collection_name="persist_col", dimension=384)
    service1.upsert_vectors(
        chunk_ids=["saved_c0", "saved_c1"],
        embeddings=[_make_sample_vector(384, 0.1), _make_sample_vector(384, 0.2)],
        documents=["Doc text 1", "Doc text 2"],
        metadatas=[{"document_id": "docA", "page": 1}, {"document_id": "docA", "page": 2}],
    )
    assert service1.count() == 2

    # 2. Re-instantiate service against the same directory
    service2 = VectorStoreService(persist_dir=chroma_dir, collection_name="persist_col", dimension=384)
    assert service2.count() == 2
    assert set(service2.get_document_chunk_ids("docA")) == {"saved_c0", "saved_c1"}


def test_document_scoped_deletion(temp_vector_store):
    """Verify that deleting one document's vectors removes them completely while leaving other documents untouched."""
    # Insert vectors for docA and docB
    temp_vector_store.upsert_vectors(
        chunk_ids=["docA_c0", "docA_c1"],
        embeddings=[_make_sample_vector(384, 0.1), _make_sample_vector(384, 0.2)],
        documents=["A0", "A1"],
        metadatas=[{"document_id": "docA"}, {"document_id": "docA"}],
    )
    temp_vector_store.upsert_vectors(
        chunk_ids=["docB_c0"],
        embeddings=[_make_sample_vector(384, 0.3)],
        documents=["B0"],
        metadatas=[{"document_id": "docB"}],
    )

    assert temp_vector_store.count() == 3

    # Delete docA vectors
    deleted_count = temp_vector_store.delete_document_vectors("docA")
    assert deleted_count == 2

    # Verify docA vectors are gone, docB is preserved
    assert temp_vector_store.count() == 1
    assert temp_vector_store.get_document_chunk_ids("docA") == []
    assert temp_vector_store.get_document_chunk_ids("docB") == ["docB_c0"]


def test_delete_unindexed_document_returns_zero(temp_vector_store):
    """Verify that deleting an unindexed document ID safely returns 0 without raising an error."""
    assert temp_vector_store.delete_document_vectors("non_existent_doc_id_999") == 0


def test_delete_vectors_by_ids(temp_vector_store):
    """Verify deleting specific vector IDs."""
    temp_vector_store.upsert_vectors(
        chunk_ids=["id1", "id2", "id3"],
        embeddings=[_make_sample_vector(384), _make_sample_vector(384), _make_sample_vector(384)],
        documents=["t1", "t2", "t3"],
        metadatas=[{"document_id": "docX"}, {"document_id": "docX"}, {"document_id": "docX"}],
    )
    assert temp_vector_store.count() == 3

    temp_vector_store.delete_vectors_by_ids(["id2"])
    assert temp_vector_store.count() == 2
    assert set(temp_vector_store.get_document_chunk_ids("docX")) == {"id1", "id3"}


def test_upsert_validation_batch_mismatch(temp_vector_store):
    """Verify that mismatched batch list lengths raise VectorValidationError."""
    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.upsert_vectors(
            chunk_ids=["id1", "id2"],
            embeddings=[_make_sample_vector(384)],  # Only 1 embedding for 2 IDs
            documents=["t1", "t2"],
            metadatas=[{"document_id": "doc1"}, {"document_id": "doc1"}],
        )
    assert "mismatch" in str(exc_info.value).lower()


def test_upsert_validation_invalid_dimension(temp_vector_store):
    """Verify that vectors with incorrect dimensions raise VectorValidationError."""
    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.upsert_vectors(
            chunk_ids=["id1"],
            embeddings=[_make_sample_vector(128)],  # Expected 384
            documents=["t1"],
            metadatas=[{"document_id": "doc1"}],
        )
    assert "expected 384" in str(exc_info.value).lower()


def test_upsert_validation_non_finite_values(temp_vector_store):
    """Verify that NaN or Inf values raise VectorValidationError."""
    invalid_vec = _make_sample_vector(384)
    invalid_vec[10] = float("nan")

    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.upsert_vectors(
            chunk_ids=["id1"],
            embeddings=[invalid_vec],
            documents=["t1"],
            metadatas=[{"document_id": "doc1"}],
        )
    assert "non-finite" in str(exc_info.value).lower()


def test_upsert_validation_missing_document_id(temp_vector_store):
    """Verify that metadata missing 'document_id' raises VectorValidationError."""
    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.upsert_vectors(
            chunk_ids=["id1"],
            embeddings=[_make_sample_vector(384)],
            documents=["t1"],
            metadatas=[{"author": "Student"}],  # Missing required 'document_id'
        )
    assert "document_id" in str(exc_info.value).lower()


def test_upsert_validation_unsupported_metadata_type(temp_vector_store):
    """Verify that nested non-scalar metadata raises VectorValidationError."""
    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.upsert_vectors(
            chunk_ids=["id1"],
            embeddings=[_make_sample_vector(384)],
            documents=["t1"],
            metadatas=[{"document_id": "doc1", "nested": {"bad": "type"}}],
        )
    assert "unsupported type" in str(exc_info.value).lower()


def test_upsert_empty_batch_is_noop(temp_vector_store):
    """Verify that passing empty lists is a safe no-op."""
    temp_vector_store.upsert_vectors([], [], [], [])
    assert temp_vector_store.count() == 0


def test_collection_initialization_error_sanitization(tmp_path):
    """Verify that collection initialization errors are wrapped in CollectionInitializationError without leaking paths."""
    service = VectorStoreService(persist_dir=tmp_path / "bad_chroma")

    with patch("chromadb.PersistentClient", side_effect=RuntimeError("Internal driver crashed")):
        with pytest.raises(CollectionInitializationError) as exc_info:
            service.count()

        assert "failed to initialize chromadb collection" in str(exc_info.value).lower()
        assert "C:\\Users" not in str(exc_info.value)


def test_query_vectors_empty_collection(temp_vector_store):
    """Verify that querying an empty collection safely returns an empty list."""
    query_vec = _make_sample_vector(384, 0.1)
    results = temp_vector_store.query_vectors(query_vec, top_k=5)
    assert results == []


def test_query_vectors_ranking_and_cosine_distance(temp_vector_store):
    """Verify that similarity search returns records ordered by cosine distance with metadata and text."""
    # Build 3 controlled orthogonal/angled 384-d vectors:
    # Vec A: identical direction to query -> cosine distance ~0.0
    vec_a = [0.0] * 384
    vec_a[0] = 1.0

    # Vec B: 45 degree angle -> cosine distance ~0.2929
    vec_b = [0.0] * 384
    vec_b[0] = 0.70710678
    vec_b[1] = 0.70710678

    # Vec C: 90 degree angle (orthogonal) -> cosine distance ~1.0
    vec_c = [0.0] * 384
    vec_c[1] = 1.0

    temp_vector_store.upsert_vectors(
        chunk_ids=["chunk_c", "chunk_a", "chunk_b"],
        embeddings=[vec_c, vec_a, vec_b],
        documents=["Orthogonal text C", "Exact match text A", "Close angle text B"],
        metadatas=[
            {"document_id": "doc1", "document_name": "os.pdf", "page_number": 3, "chunk_index": 2},
            {"document_id": "doc1", "document_name": "os.pdf", "page_number": 1, "chunk_index": 0},
            {"document_id": "doc1", "document_name": "os.pdf", "page_number": 2, "chunk_index": 1},
        ],
    )

    query_vec = [0.0] * 384
    query_vec[0] = 1.0

    results = temp_vector_store.query_vectors(query_vec, top_k=3)

    assert len(results) == 3
    # Ordered by nearest distance: A first, then B, then C
    assert results[0]["chunk_id"] == "chunk_a"
    assert results[0]["text"] == "Exact match text A"
    assert results[0]["metadata"]["page_number"] == 1
    assert pytest.approx(results[0]["distance"], abs=1e-4) == 0.0

    assert results[1]["chunk_id"] == "chunk_b"
    assert results[1]["text"] == "Close angle text B"
    assert pytest.approx(results[1]["distance"], abs=1e-3) == 0.293

    assert results[2]["chunk_id"] == "chunk_c"
    assert results[2]["text"] == "Orthogonal text C"
    assert pytest.approx(results[2]["distance"], abs=1e-3) == 1.0


def test_query_vectors_document_filtering(temp_vector_store):
    """Verify that document_id filter strictly restricts returned chunks to the specified document."""
    vec1 = _make_sample_vector(384, 0.1)
    vec2 = _make_sample_vector(384, 0.1)

    temp_vector_store.upsert_vectors(
        chunk_ids=["docA_c0", "docB_c0"],
        embeddings=[vec1, vec2],
        documents=["Doc A content", "Doc B content"],
        metadatas=[{"document_id": "docA", "title": "A"}, {"document_id": "docB", "title": "B"}],
    )

    # Filter for docA only
    results_a = temp_vector_store.query_vectors(vec1, top_k=5, document_id="docA")
    assert len(results_a) == 1
    assert results_a[0]["chunk_id"] == "docA_c0"
    assert results_a[0]["metadata"]["document_id"] == "docA"

    # Filter for docB only
    results_b = temp_vector_store.query_vectors(vec1, top_k=5, document_id="docB")
    assert len(results_b) == 1
    assert results_b[0]["chunk_id"] == "docB_c0"
    assert results_b[0]["metadata"]["document_id"] == "docB"

    # Filter for non-existent document in indexed store returns empty list
    results_none = temp_vector_store.query_vectors(vec1, top_k=5, document_id="nonexistent_doc")
    assert results_none == []


def test_query_vectors_top_k_exceeds_record_count(temp_vector_store):
    """Verify that asking for top_k > available records safely returns all available records without error."""
    temp_vector_store.upsert_vectors(
        chunk_ids=["only_c0"],
        embeddings=[_make_sample_vector(384, 0.05)],
        documents=["Single chunk"],
        metadatas=[{"document_id": "single_doc"}],
    )

    results = temp_vector_store.query_vectors(_make_sample_vector(384, 0.05), top_k=20)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "only_c0"


def test_query_vectors_validation_dimension_mismatch(temp_vector_store):
    """Verify that query vectors with mismatched dimensionality raise VectorValidationError."""
    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.query_vectors([0.1] * 128, top_k=5)
    assert "expected dimension 384" in str(exc_info.value).lower()


def test_query_vectors_validation_non_finite_values(temp_vector_store):
    """Verify that query vectors containing NaN or Inf raise VectorValidationError."""
    nan_vec = _make_sample_vector(384)
    nan_vec[5] = float("nan")

    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.query_vectors(nan_vec, top_k=5)
    assert "non-finite" in str(exc_info.value).lower()

    inf_vec = _make_sample_vector(384)
    inf_vec[12] = float("inf")

    with pytest.raises(VectorValidationError) as exc_info:
        temp_vector_store.query_vectors(inf_vec, top_k=5)
    assert "non-finite" in str(exc_info.value).lower()


def test_query_vectors_validation_invalid_top_k(temp_vector_store):
    """Verify that invalid top_k values (<= 0, non-int, bool) raise VectorValidationError."""
    valid_vec = _make_sample_vector(384)

    for invalid_k in [0, -1, -10, "5", True, False, 3.5]:
        with pytest.raises(VectorValidationError) as exc_info:
            temp_vector_store.query_vectors(valid_vec, top_k=invalid_k)
        assert "top_k must be an integer" in str(exc_info.value).lower()


def test_query_vectors_validation_invalid_document_id(temp_vector_store):
    """Verify that invalid document_id filter values raise VectorValidationError."""
    valid_vec = _make_sample_vector(384)

    for bad_doc_id in ["", "   ", 123, ["list"]]:
        with pytest.raises(VectorValidationError) as exc_info:
            temp_vector_store.query_vectors(valid_vec, top_k=5, document_id=bad_doc_id)
        assert "document_id filter must be a non-empty string" in str(exc_info.value).lower()


def test_query_vectors_persistence_error_sanitization(temp_vector_store):
    """Verify that ChromaDB query failures are wrapped into VectorPersistenceError without leaking internals."""
    temp_vector_store.upsert_vectors(
        chunk_ids=["c0"],
        embeddings=[_make_sample_vector(384)],
        documents=["text"],
        metadatas=[{"document_id": "d0"}],
    )

    with patch.object(temp_vector_store._get_collection(), "query", side_effect=RuntimeError("Secret driver crash at C:\\internal\\path")):
        with pytest.raises(VectorPersistenceError) as exc_info:
            temp_vector_store.query_vectors(_make_sample_vector(384), top_k=5)
        assert "failed to query vector database" in str(exc_info.value).lower()
        assert "C:\\internal" not in str(exc_info.value)

