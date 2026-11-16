"""Tests for Multi-Document Semantic Retrieval and Grounded Answer Generation.

Verifies:
1. Single-document retrieval.
2. Multi-document retrieval.
3. All-document retrieval.
4. Selected-document retrieval (unselected documents excluded).
5. Balanced retrieval allocation (top_k=5 across 3 docs -> quotas 1, 1, 1 with 2 fallback slots).
6. Global relevance fallback.
7. Documents with no relevant chunks or unindexed documents handled gracefully.
8. Multiple-document citation provenance in answers.
9. Invalid document IDs raising DocumentNotFoundError / 404.
10. Backward compatibility with existing single document_id requests.
11. Deduplication using stable chunk IDs.
12. Configurable RETRIEVAL_MIN_SIMILARITY threshold filtering.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, settings
from app.main import app
from app.rag.embeddings import FakeEmbeddingService
from app.rag.vectorstore import VectorStoreService
from app.schemas.answer import AskRequest, AskResponse
from app.schemas.retrieval import SearchRequest, SearchResponse, SearchResultItem
from app.services.answer_generation_service import (
    AnswerGenerationService,
    get_answer_generation_service,
)
from app.services.document_service import DocumentNotFoundError, DocumentService
from app.services.retrieval_service import (
    QueryValidationError,
    RetrievalService,
    get_retrieval_service,
)


@pytest.fixture
def multi_doc_env(tmp_path: Path):
    """Provides an isolated RetrievalService with 3 seeded documents."""
    upload_dir = tmp_path / "uploads"
    metadata_file = tmp_path / "data" / "documents.json"
    chunks_dir = tmp_path / "data" / "chunks"
    chroma_dir = tmp_path / "data" / "chroma"

    doc_service = DocumentService(
        upload_dir=upload_dir,
        metadata_file=metadata_file,
        chunks_dir=chunks_dir,
    )
    fake_embeddings = FakeEmbeddingService(dimension=384)
    vector_store = VectorStoreService(
        persist_dir=chroma_dir,
        collection_name="test_multi_doc_chunks",
        dimension=384,
    )
    service = RetrievalService(
        embedding_service=fake_embeddings,
        vector_store_service=vector_store,
        document_service=doc_service,
    )

    def seed_doc(doc_id: str, filename: str, chunks_text: list[str]):
        manifest = doc_service._read_manifest()
        manifest["documents"][doc_id] = {
            "id": doc_id,
            "filename": filename,
            "content_type": "application/pdf",
            "size_bytes": 1024,
            "uploaded_at": "2026-11-01T10:00:00+00:00",
        }
        doc_service._write_manifest_atomic(manifest)

        if not chunks_text:
            return

        chunk_ids = [f"{doc_id}_c{i}" for i in range(len(chunks_text))]
        embs = fake_embeddings.embed_texts(chunks_text)
        metas = [
            {
                "document_id": doc_id,
                "document_name": filename,
                "page_number": i + 1,
                "chunk_index": i,
                "char_count": len(t),
            }
            for i, t in enumerate(chunks_text)
        ]
        vector_store.upsert_vectors(
            chunk_ids=chunk_ids,
            embeddings=embs,
            documents=chunks_text,
            metadatas=metas,
        )

    return {
        "service": service,
        "doc_service": doc_service,
        "embedding_service": fake_embeddings,
        "vector_store": vector_store,
        "seed_doc": seed_doc,
    }


# ---------------------------------------------------------------------------
# 1. Single-document retrieval
# ---------------------------------------------------------------------------


def test_single_document_retrieval(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_a", "DocA.pdf", ["Alpha chunk 1", "Alpha chunk 2"])
    seed("doc_b", "DocB.pdf", ["Beta chunk 1", "Beta chunk 2"])
    service: RetrievalService = multi_doc_env["service"]

    resp = service.search(query="Alpha", top_k=5, document_id="doc_a")
    assert resp.results_count == 2
    for r in resp.results:
        assert r.document_id == "doc_a"
        assert r.document_name == "DocA.pdf"


# ---------------------------------------------------------------------------
# 2. Multi-document retrieval
# ---------------------------------------------------------------------------


def test_multi_document_retrieval(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_a", "DocA.pdf", ["Operating systems manage CPU and memory."])
    seed("doc_b", "DocB.pdf", ["Networks manage packets and routing."])
    service: RetrievalService = multi_doc_env["service"]

    resp = service.search(
        query="manage systems",
        top_k=4,
        document_ids=["doc_a", "doc_b"],
    )
    assert resp.results_count == 2
    doc_ids = {r.document_id for r in resp.results}
    assert doc_ids == {"doc_a", "doc_b"}


# ---------------------------------------------------------------------------
# 3. All-document retrieval
# ---------------------------------------------------------------------------


def test_all_document_retrieval(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_a", "DocA.pdf", ["Algorithms analysis", "Data structures"])
    seed("doc_b", "DocB.pdf", ["Database indexing", "SQL queries"])
    service: RetrievalService = multi_doc_env["service"]

    # Both document_id=None and document_ids=None
    resp = service.search(query="data", top_k=10, document_id=None, document_ids=None)
    assert resp.results_count == 4
    doc_ids = {r.document_id for r in resp.results}
    assert doc_ids == {"doc_a", "doc_b"}

    # Explicit empty list document_ids=[]
    resp_empty = service.search(query="data", top_k=10, document_ids=[])
    assert resp_empty.results_count == 4


# ---------------------------------------------------------------------------
# 4. Selected-document retrieval (unselected excluded)
# ---------------------------------------------------------------------------


def test_selected_document_retrieval_excludes_unselected(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_1", "Doc1.pdf", ["Linear algebra vectors", "Matrix multiplication"])
    seed("doc_2", "Doc2.pdf", ["Calculus derivatives", "Integration rules"])
    seed("doc_3", "Doc3.pdf", ["Probability distributions", "Bayesian inference"])
    service: RetrievalService = multi_doc_env["service"]

    resp = service.search(
        query="math",
        top_k=6,
        document_ids=["doc_1", "doc_2"],
    )
    assert resp.results_count > 0
    retrieved_doc_ids = {r.document_id for r in resp.results}
    assert "doc_3" not in retrieved_doc_ids
    assert retrieved_doc_ids.issubset({"doc_1", "doc_2"})


# ---------------------------------------------------------------------------
# 5. Balanced retrieval allocation & quotas (top_k=5, 3 docs -> 1, 1, 1 + 2 fallback)
# ---------------------------------------------------------------------------


def test_balanced_retrieval_allocation_and_quotas():
    """Verify top_k=5 across 3 docs produces initial quotas of 1, 1, 1 with 2 fallback slots."""
    mock_vs = MagicMock(spec=VectorStoreService)
    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = [0.1] * 384
    mock_doc_service = MagicMock(spec=DocumentService)

    # Documents exist in manifest
    mock_doc_service.get_document_record.side_effect = lambda did: {"id": did, "filename": f"{did}.pdf"}

    # Mock query_vectors returns per document
    def mock_query(query_embedding, top_k, document_id=None, document_ids=None):
        if document_id == "doc1":
            return [
                {
                    "chunk_id": "c1_1",
                    "text": "d1 c1",
                    "distance": 0.10,
                    "metadata": {"document_id": "doc1", "document_name": "Doc1.pdf", "page_number": 1, "chunk_index": 0},
                },
                {
                    "chunk_id": "c1_2",
                    "text": "d1 c2",
                    "distance": 0.20,
                    "metadata": {"document_id": "doc1", "document_name": "Doc1.pdf", "page_number": 2, "chunk_index": 1},
                },
                {
                    "chunk_id": "c1_3",
                    "text": "d1 c3",
                    "distance": 0.30,
                    "metadata": {"document_id": "doc1", "document_name": "Doc1.pdf", "page_number": 3, "chunk_index": 2},
                },
            ]
        elif document_id == "doc2":
            return [
                {
                    "chunk_id": "c2_1",
                    "text": "d2 c1",
                    "distance": 0.15,
                    "metadata": {"document_id": "doc2", "document_name": "Doc2.pdf", "page_number": 1, "chunk_index": 0},
                },
                {
                    "chunk_id": "c2_2",
                    "text": "d2 c2",
                    "distance": 0.25,
                    "metadata": {"document_id": "doc2", "document_name": "Doc2.pdf", "page_number": 2, "chunk_index": 1},
                },
            ]
        elif document_id == "doc3":
            return [
                {
                    "chunk_id": "c3_1",
                    "text": "d3 c1",
                    "distance": 0.40,
                    "metadata": {"document_id": "doc3", "document_name": "Doc3.pdf", "page_number": 1, "chunk_index": 0},
                },
            ]
        return []

    mock_vs.query_vectors.side_effect = mock_query

    service = RetrievalService(
        embedding_service=mock_emb,
        vector_store_service=mock_vs,
        document_service=mock_doc_service,
    )

    resp = service.search(
        query="test query",
        top_k=5,
        document_ids=["doc1", "doc2", "doc3"],
    )

    # Initial quota = floor(5 / 3) = 1.
    # doc1 allocates c1_1 (dist 0.10). Remaining c1_2 (0.20), c1_3 (0.30) to fallback pool.
    # doc2 allocates c2_1 (dist 0.15). Remaining c2_2 (0.25) to fallback pool.
    # doc3 allocates c3_1 (dist 0.40). Remaining: none.
    # Allocated so far: c1_1, c2_1, c3_1 (3 chunks).
    # Remaining slots = 2.
    # Fallback pool sorted by distance: c1_2 (0.20), c2_2 (0.25), c1_3 (0.30).
    # Takes c1_2 and c2_2!
    # Final results sorted by distance:
    # 1. c1_1 (0.10)
    # 2. c2_1 (0.15)
    # 3. c1_2 (0.20)
    # 4. c2_2 (0.25)
    # 5. c3_1 (0.40)
    assert resp.results_count == 5
    result_ids = [r.chunk_id for r in resp.results]
    assert result_ids == ["c1_1", "c2_1", "c1_2", "c2_2", "c3_1"]


# ---------------------------------------------------------------------------
# 6. Global relevance fallback when a document has fewer candidates
# ---------------------------------------------------------------------------


def test_global_relevance_fallback_fills_slots(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_x", "DocX.pdf", ["X chunk 1", "X chunk 2", "X chunk 3", "X chunk 4"])
    seed("doc_y", "DocY.pdf", ["Y single chunk"])  # Only 1 chunk
    service: RetrievalService = multi_doc_env["service"]

    resp = service.search(
        query="chunk",
        top_k=4,
        document_ids=["doc_x", "doc_y"],
    )
    assert resp.results_count == 4
    x_count = sum(1 for r in resp.results if r.document_id == "doc_x")
    y_count = sum(1 for r in resp.results if r.document_id == "doc_y")
    assert y_count == 1
    assert x_count == 3


# ---------------------------------------------------------------------------
# 7. Documents with no relevant chunks / unindexed documents
# ---------------------------------------------------------------------------


def test_document_with_no_chunks_handled_gracefully(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_has_chunks", "HasChunks.pdf", ["Valid chunk 1", "Valid chunk 2", "Valid chunk 3"])
    seed("doc_empty", "Empty.pdf", [])  # Registered in manifest but 0 chunks indexed
    service: RetrievalService = multi_doc_env["service"]

    resp = service.search(
        query="Valid",
        top_k=3,
        document_ids=["doc_has_chunks", "doc_empty"],
    )
    # Empty document does not crash or contribute results; valid document fills slots
    assert resp.results_count == 3
    for r in resp.results:
        assert r.document_id == "doc_has_chunks"


# ---------------------------------------------------------------------------
# 8. Multiple-document citations provenance
# ---------------------------------------------------------------------------


def test_multiple_document_citations_provenance():
    chunk_a = SearchResultItem(
        chunk_id="chk_a1",
        document_id="doc_a",
        document_name="Compilers.pdf",
        page_number=12,
        chunk_index=0,
        text="Lexical analysis produces tokens.",
        distance=0.1,
        similarity=0.9,
    )
    chunk_b = SearchResultItem(
        chunk_id="chk_b1",
        document_id="doc_b",
        document_name="Architecture.pdf",
        page_number=45,
        chunk_index=2,
        text="Pipelining overlaps instruction execution.",
        distance=0.15,
        similarity=0.85,
    )

    mock_retrieval = MagicMock(spec=RetrievalService)
    mock_retrieval.search.return_value = SearchResponse(
        query="Explain compilation and CPU pipelines.",
        results_count=2,
        results=[chunk_a, chunk_b],
    )

    class FakeGeminiClient:
        def __init__(self):
            self.models = MagicMock()
            resp = MagicMock()
            resp.text = "Compilers tokenize source code [S1], and processors use pipelining to accelerate execution [S2]."
            self.models.generate_content.return_value = resp

    service = AnswerGenerationService(
        retrieval_service=mock_retrieval,
        gemini_client=FakeGeminiClient(),
    )

    req = AskRequest(
        question="Explain compilation and CPU pipelines.",
        top_k=2,
        document_ids=["doc_a", "doc_b"],
    )
    answer_resp = service.generate_answer(req)

    assert len(answer_resp.citations) == 2
    cit_a = next(c for c in answer_resp.citations if c.source_id == "S1")
    assert cit_a.document_id == "doc_a"
    assert cit_a.document_name == "Compilers.pdf"
    assert cit_a.page_number == 12
    assert cit_a.chunk_id == "chk_a1"

    cit_b = next(c for c in answer_resp.citations if c.source_id == "S2")
    assert cit_b.document_id == "doc_b"
    assert cit_b.document_name == "Architecture.pdf"
    assert cit_b.page_number == 45
    assert cit_b.chunk_id == "chk_b1"


# ---------------------------------------------------------------------------
# 9. Invalid document IDs
# ---------------------------------------------------------------------------


def test_invalid_document_ids_raise_not_found(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("doc_valid", "Valid.pdf", ["Sample content."])
    service: RetrievalService = multi_doc_env["service"]

    with pytest.raises(DocumentNotFoundError):
        service.search(
            query="test",
            top_k=5,
            document_ids=["doc_valid", "non_existent_doc_id"],
        )


def test_invalid_document_ids_parameter_validation(multi_doc_env):
    service: RetrievalService = multi_doc_env["service"]

    # Not a list
    with pytest.raises(QueryValidationError):
        service.search(query="test", document_ids="not_a_list")  # type: ignore

    # Element is whitespace
    with pytest.raises(QueryValidationError):
        service.search(query="test", document_ids=["doc1", "   "])


# ---------------------------------------------------------------------------
# 10. Backward compatibility with existing requests
# ---------------------------------------------------------------------------


def test_backward_compatibility_single_document_id(multi_doc_env):
    seed = multi_doc_env["seed_doc"]
    seed("legacy_doc", "Legacy.pdf", ["Legacy content chunk 1", "Legacy content chunk 2"])
    service: RetrievalService = multi_doc_env["service"]

    # Legacy invocation with document_id only
    resp = service.search(query="Legacy", top_k=2, document_id="legacy_doc")
    assert resp.results_count == 2
    assert resp.results[0].document_id == "legacy_doc"


# ---------------------------------------------------------------------------
# 11. Deduplication using stable chunk IDs
# ---------------------------------------------------------------------------


def test_candidate_deduplication():
    mock_vs = MagicMock(spec=VectorStoreService)
    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = [0.1] * 384
    mock_doc_service = MagicMock(spec=DocumentService)
    mock_doc_service.get_document_record.side_effect = lambda did: {"id": did, "filename": f"{did}.pdf"}

    duplicate_rec = {
        "chunk_id": "shared_chk_01",
        "text": "Shared content",
        "distance": 0.1,
        "metadata": {"document_id": "doc1", "document_name": "Doc1.pdf", "page_number": 1, "chunk_index": 0},
    }

    mock_vs.query_vectors.return_value = [duplicate_rec, duplicate_rec]

    service = RetrievalService(
        embedding_service=mock_emb,
        vector_store_service=mock_vs,
        document_service=mock_doc_service,
    )

    resp = service.search(query="test", top_k=5, document_ids=["doc1"])
    assert resp.results_count == 1
    assert resp.results[0].chunk_id == "shared_chk_01"


# ---------------------------------------------------------------------------
# 12. Configurable RETRIEVAL_MIN_SIMILARITY threshold filtering
# ---------------------------------------------------------------------------


def test_configurable_min_similarity_threshold():
    mock_vs = MagicMock(spec=VectorStoreService)
    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = [0.1] * 384
    mock_doc_service = MagicMock(spec=DocumentService)
    mock_doc_service.get_document_record.side_effect = lambda did: {"id": did, "filename": f"{did}.pdf"}

    # Chunk with high distance (0.8 -> similarity 0.2)
    low_sim_chunk = {
        "chunk_id": "c_low",
        "text": "Irrelevant text",
        "distance": 0.8,
        "metadata": {"document_id": "doc1", "document_name": "Doc1.pdf", "page_number": 1, "chunk_index": 0},
    }
    # Chunk with low distance (0.1 -> similarity 0.9)
    high_sim_chunk = {
        "chunk_id": "c_high",
        "text": "Highly relevant text",
        "distance": 0.1,
        "metadata": {"document_id": "doc1", "document_name": "Doc1.pdf", "page_number": 2, "chunk_index": 1},
    }

    mock_vs.query_vectors.return_value = [high_sim_chunk, low_sim_chunk]

    service = RetrievalService(
        embedding_service=mock_emb,
        vector_store_service=mock_vs,
        document_service=mock_doc_service,
    )

    with patch.object(settings, "RETRIEVAL_MIN_SIMILARITY", 0.5):
        resp = service.search(query="test", top_k=5, document_ids=["doc1", "doc2"])
        # c_low has similarity 0.2 < 0.5, so it must be excluded
        assert resp.results_count == 1
        assert resp.results[0].chunk_id == "c_high"


# ---------------------------------------------------------------------------
# 13. API Endpoints Multi-Document Validation
# ---------------------------------------------------------------------------


def test_api_search_endpoint_with_document_ids():
    client = TestClient(app)
    mock_service = MagicMock(spec=RetrievalService)
    mock_service.search.return_value = SearchResponse(
        query="test",
        results_count=1,
        results=[
            SearchResultItem(
                chunk_id="c1",
                document_id="d1",
                document_name="D1.pdf",
                page_number=1,
                chunk_index=0,
                text="sample",
                distance=0.1,
                similarity=0.9,
            )
        ],
    )

    app.dependency_overrides[get_retrieval_service] = lambda: mock_service
    try:
        response = client.post(
            "/api/search",
            json={"query": "test query", "top_k": 3, "document_ids": ["d1", "d2"]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["results_count"] == 1
        mock_service.search.assert_called_once_with(
            query="test query",
            top_k=3,
            document_ids=["d1", "d2"],
        )
    finally:
        app.dependency_overrides.pop(get_retrieval_service, None)


def test_api_ask_endpoint_with_document_ids():
    client = TestClient(app)
    mock_answer_service = MagicMock(spec=AnswerGenerationService)
    mock_answer_service.generate_answer.return_value = AskResponse(
        question="test question",
        answer="Grounded answer [S1].",
        citations=[],
        retrieved_chunks_count=1,
        insufficient_evidence=False,
    )

    app.dependency_overrides[get_answer_generation_service] = lambda: mock_answer_service
    try:
        response = client.post(
            "/api/ask",
            json={"question": "test question", "top_k": 3, "document_ids": ["d1", "d2"]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Grounded answer [S1]."
        called_req = mock_answer_service.generate_answer.call_args[0][0]
        assert called_req.document_ids == ["d1", "d2"]
    finally:
        app.dependency_overrides.pop(get_answer_generation_service, None)
