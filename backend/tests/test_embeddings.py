"""Tests for EmbeddingService and FakeEmbeddingService.

Validates model reuse, batching, output count, dimensionality (384),
finite numerical values, and failure handling.
All tests in this file run 100% offline using FakeEmbeddingService or mocks.
"""

import math
from unittest.mock import MagicMock, patch
import pytest

from app.core.config import settings
from app.rag.embeddings import (
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingService,
    EmbeddingValidationError,
    FakeEmbeddingService,
    ModelLoadError,
)


def test_fake_embedding_service_dimensions_and_finite_values():
    """Verify that FakeEmbeddingService generates vectors with the configured 384 dimensions and finite numbers."""
    service = FakeEmbeddingService()
    assert service.dimension == 384

    texts = [
        "Data structures and algorithms in Python.",
        "Operating systems virtual memory paging.",
    ]
    vectors = service.embed_texts(texts)

    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == 384
        assert all(isinstance(x, float) for x in vec)
        assert all(math.isfinite(x) for x in vec)


def test_fake_embedding_service_deterministic():
    """Verify that FakeEmbeddingService is completely deterministic: same input -> same vector."""
    service = FakeEmbeddingService()

    vec1 = service.embed_texts(["CampusIQ architecture design"])[0]
    vec2 = service.embed_texts(["CampusIQ architecture design"])[0]
    vec_diff = service.embed_texts(["Different academic subject"])[0]

    assert vec1 == vec2
    assert vec1 != vec_diff


def test_fake_embedding_empty_input():
    """Verify that passing an empty list returns an empty list without error."""
    service = FakeEmbeddingService()
    assert service.embed_texts([]) == []


def test_fake_embedding_embed_query():
    """Verify that embed_query returns a single vector of length 384."""
    service = FakeEmbeddingService()
    query_vec = service.embed_query("What is virtual memory?")

    assert len(query_vec) == 384
    assert all(math.isfinite(x) for x in query_vec)


def test_fake_embedding_batch_processing():
    """Verify batch embedding generation for a large list of text chunks."""
    service = FakeEmbeddingService()
    texts = [f"Academic textbook chunk number {i}" for i in range(50)]
    vectors = service.embed_texts(texts)

    assert len(vectors) == 50
    for vec in vectors:
        assert len(vec) == 384


def test_embedding_service_empty_input():
    """Verify that production EmbeddingService returns an empty list on empty input without loading the model."""
    service = EmbeddingService()
    result = service.embed_texts([])
    assert result == []
    # Model should not have been loaded
    assert service._model is None


def test_embedding_service_dimension_mismatch_raises_error():
    """Verify that an output vector with an incorrect dimension raises EmbeddingDimensionError."""
    service = EmbeddingService(dimension=384)

    # Mock model that returns wrong dimension (e.g. 512 instead of 384)
    mock_model = MagicMock()
    mock_model.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 512])
    service._model = mock_model

    with pytest.raises(EmbeddingDimensionError) as exc_info:
        service.embed_texts(["Test text"])

    assert "expected 384" in str(exc_info.value).lower()


def test_embedding_service_non_finite_values_raise_error():
    """Verify that NaN or Inf values in embeddings raise EmbeddingValidationError."""
    service = EmbeddingService(dimension=3)

    mock_model = MagicMock()
    # Vector contains NaN
    mock_model.encode.return_value = MagicMock(tolist=lambda: [[0.1, float("nan"), 0.3]])
    service._model = mock_model

    with pytest.raises(EmbeddingValidationError) as exc_info:
        service.embed_texts(["Test text"])

    assert "non-finite" in str(exc_info.value).lower()


def test_embedding_service_count_mismatch_raises_error():
    """Verify that a mismatch between input text count and output vector count raises EmbeddingValidationError."""
    service = EmbeddingService(dimension=384)

    mock_model = MagicMock()
    # 2 inputs, but mock returns only 1 vector
    mock_model.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 384])
    service._model = mock_model

    with pytest.raises(EmbeddingValidationError) as exc_info:
        service.embed_texts(["Text 1", "Text 2"])

    assert "count" in str(exc_info.value).lower()


def test_embedding_service_model_reuse():
    """Verify that EmbeddingService initializes the underlying model only once and reuses it."""
    service = EmbeddingService()

    mock_st_module = MagicMock()
    mock_instance = MagicMock()
    mock_instance.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 384])
    mock_st_module.SentenceTransformer.return_value = mock_instance

    with patch.dict("sys.modules", {"sentence_transformers": mock_st_module}):
        # First call loads model
        service.embed_texts(["Hello world"])
        assert mock_st_module.SentenceTransformer.call_count == 1

        # Second call reuses existing model instance
        service.embed_texts(["Second call"])
        assert mock_st_module.SentenceTransformer.call_count == 1


def test_embedding_service_model_load_failure_raises_model_load_error():
    """Verify that model loading failures are wrapped in ModelLoadError with sanitized detail."""
    service = EmbeddingService(model_name="nonexistent-model-name-xyz")

    mock_st_module = MagicMock()
    mock_st_module.SentenceTransformer.side_effect = RuntimeError("Disk connection error")

    with patch.dict("sys.modules", {"sentence_transformers": mock_st_module}):
        with pytest.raises(ModelLoadError) as exc_info:
            service.embed_texts(["Sample text"])

        assert "failed to load embedding model" in str(exc_info.value).lower()
        # Verify no absolute user path or internal trace is exposed in the direct message
        assert "C:\\Users" not in str(exc_info.value)
