"""Dense vector embedding service using sentence-transformers.

Encapsulates model initialization, batching, dimensionality enforcement,
and numerical finite-value validation. Fully decoupled from FastAPI HTTP concerns.
"""

from abc import ABC, abstractmethod
import hashlib
import math
import random
from typing import List, Optional

from app.core.config import settings


class EmbeddingError(Exception):
    """Base exception for embedding operations."""
    pass


class ModelLoadError(EmbeddingError):
    """Raised when the embedding model weights fail to load."""
    pass


class EmbeddingDimensionError(EmbeddingError):
    """Raised when the generated embedding vector dimensionality does not match the configured dimension."""
    pass


class EmbeddingValidationError(EmbeddingError):
    """Raised when output vectors fail validation (count mismatch, NaN, Inf, or non-finite values)."""
    pass


class BaseEmbeddingService(ABC):
    """Abstract interface for embedding services."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Returns the fixed embedding dimensionality."""
        pass

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Encodes a list of texts into dense vector embeddings.

        Args:
            texts: List of text strings to embed.

        Returns:
            List[List[float]]: List of float vectors of length equal to self.dimension.

        Raises:
            EmbeddingDimensionError: If output dimension != self.dimension.
            EmbeddingValidationError: If vector count != text count or non-finite values are found.
        """
        pass

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Encodes a single query string into an embedding vector.

        Args:
            text: Query string.

        Returns:
            List[float]: Single dense vector of length self.dimension.
        """
        pass


class EmbeddingService(BaseEmbeddingService):
    """Production embedding service using local SentenceTransformers models."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self._dimension = dimension if dimension is not None else settings.EMBEDDING_DIMENSION
        self.batch_size = batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE
        self._model = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_model(self):
        """Loads and caches the SentenceTransformer model in memory.

        Raises:
            ModelLoadError: If loading model weights fails.
        """
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load embedding model '{self.model_name}'."
                ) from exc
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Encodes a batch of texts into dense vectors and validates the output.

        Args:
            texts: List of strings to encode.

        Returns:
            List[List[float]]: List of 384-dimensional dense float vectors.

        Raises:
            EmbeddingDimensionError: If any output vector has dimension != self.dimension.
            EmbeddingValidationError: If output count does not match input count, or values are NaN/Inf.
        """
        if not texts:
            return []

        model = self._get_model()

        try:
            embeddings_array = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            raw_vectors = embeddings_array.tolist()
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        # 1. Output count validation
        if len(raw_vectors) != len(texts):
            raise EmbeddingValidationError(
                f"Generated embedding count ({len(raw_vectors)}) does not match input text count ({len(texts)})."
            )

        # 2. Dimensionality and finite numerical value validation
        validated_vectors: List[List[float]] = []
        for idx, vec in enumerate(raw_vectors):
            if len(vec) != self.dimension:
                raise EmbeddingDimensionError(
                    f"Vector at index {idx} has dimension {len(vec)}, expected {self.dimension}."
                )

            for val_idx, val in enumerate(vec):
                if not math.isfinite(val):
                    raise EmbeddingValidationError(
                        f"Non-finite value ({val}) encountered in vector {idx} at position {val_idx}."
                    )

            validated_vectors.append([float(x) for x in vec])

        return validated_vectors

    def embed_query(self, text: str) -> List[float]:
        """Encodes a single query string into an embedding vector."""
        vectors = self.embed_texts([text])
        if not vectors:
            raise EmbeddingValidationError("Failed to generate embedding for empty query.")
        return vectors[0]


class FakeEmbeddingService(BaseEmbeddingService):
    """Deterministic, 100% offline fake embedding service for fast, reproducible tests.

    Produces normalized 384-dimensional vectors based on text SHA-256 hash.
    Requires no model download, no GPU, and zero network calls.
    """

    def __init__(self, dimension: Optional[int] = None) -> None:
        self._dimension = dimension if dimension is not None else settings.EMBEDDING_DIMENSION

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates deterministic unit vectors matching the configured dimension."""
        if not texts:
            return []

        vectors: List[List[float]] = []
        for text in texts:
            # Deterministic pseudo-random vector seeded by text content
            seed = hashlib.sha256(text.encode("utf-8")).digest()
            rng = random.Random(seed)
            raw = [rng.gauss(0.0, 1.0) for _ in range(self.dimension)]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vec = [x / norm for x in raw]

            # Enforce the exact same validation rules
            if len(vec) != self.dimension:
                raise EmbeddingDimensionError(
                    f"Vector has dimension {len(vec)}, expected {self.dimension}."
                )

            for val in vec:
                if not math.isfinite(val):
                    raise EmbeddingValidationError("Non-finite value generated in fake embedding.")

            vectors.append(vec)

        if len(vectors) != len(texts):
            raise EmbeddingValidationError("Fake embedding count does not match input count.")

        return vectors

    def embed_query(self, text: str) -> List[float]:
        """Encodes a single query string."""
        vectors = self.embed_texts([text])
        if not vectors:
            raise EmbeddingValidationError("Failed to generate fake embedding for empty query.")
        return vectors[0]


# Default singleton instance for FastAPI dependency injection
default_embedding_service: Optional[BaseEmbeddingService] = None


def get_embedding_service() -> BaseEmbeddingService:
    """FastAPI dependency provider for the embedding service.

    Lazily initializes the production EmbeddingService singleton.
    In tests, this provider should be overridden using app.dependency_overrides.
    """
    global default_embedding_service
    if default_embedding_service is None:
        default_embedding_service = EmbeddingService()
    return default_embedding_service
