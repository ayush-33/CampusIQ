"""Optional real-model smoke test for SentenceTransformers.

This test downloads (if not already cached) and initializes the real
'sentence-transformers/all-MiniLM-L6-v2' model and runs a real inference check.

NOTE: This test is marked with @pytest.mark.real_model and is automatically
excluded from the standard test suite by default in pytest.ini.

To run this test explicitly:
    pytest -m real_model -v
"""

import math
import pytest
from app.rag.embeddings import EmbeddingService


@pytest.mark.real_model
def test_real_embedding_model_smoke():
    """Smoke test running actual inference with sentence-transformers/all-MiniLM-L6-v2.

    Verifies:
      - Real weights load or are retrieved from local cache.
      - Output dimension is exactly 384.
      - All values are finite floats.
      - Normalization produces unit-length vectors.
    """
    service = EmbeddingService()
    test_text = "CampusIQ AI-powered academic knowledge assistant."

    vectors = service.embed_texts([test_text])

    assert len(vectors) == 1
    vector = vectors[0]

    # Verify dimensionality
    assert len(vector) == 384

    # Verify finite values
    assert all(isinstance(x, float) for x in vector)
    assert all(math.isfinite(x) for x in vector)

    # Verify unit normalization (Euclidean norm is ~1.0)
    norm = math.sqrt(sum(x * x for x in vector))
    assert math.isclose(norm, 1.0, rel_tol=1e-3)
