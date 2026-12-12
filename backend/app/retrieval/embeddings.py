"""Local CPU embedding provider using sentence-transformers (never Groq).

Honesty boundary:
- Embeddings are computed strictly locally using sentence-transformers/all-MiniLM-L6-v2.
- Vectors are L2-normalized so FAISS IndexFlatIP computes exact cosine similarity.
"""

from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    """Protocol for embedding text batches into L2-normalized float32 matrices."""

    model_name: str
    dimension: int

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into shape (N, D) float32 L2-normalized vectors."""

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query into shape (1, D) float32 L2-normalized vector."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise with zero-vector safety."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    """Lazily load and cache SentenceTransformer on CPU."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


class LocalEmbedder:
    """Local sentence-transformers embedder running on CPU."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimension: int = 384,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of strings into L2-normalized float32 vectors."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = _load_sentence_transformer(self.model_name)
        encoded = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return l2_normalize(encoded)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into shape (1, dimension) float32 vector."""
        return self.embed_texts([query])
