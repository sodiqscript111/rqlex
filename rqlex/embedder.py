"""Local embedding backend (sentence-transformers, on-device).

Implements the `Embedder` protocol. Vectors are L2-normalized so that cosine
similarity reduces to a dot product (consistent for both the sqlite-vec
cosine metric and the Python fallback).
"""

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from . import config

logger = logging.getLogger("reqlex")


class LocalEmbedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        logger.info("Loading embedding model %s (this may download on first use)", model_name)
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dim = self._model.get_embedding_dimension()
        else:
            self.dim = self._model.get_sentence_embedding_dimension()
        if self.dim != config.EMBEDDING_DIM:
            logger.warning(
                "Model dim %d != expected %d; check config.EMBEDDING_DIM",
                self.dim,
                config.EMBEDDING_DIM,
            )

    def _pack(self, vecs: np.ndarray) -> list[bytes]:
        vecs = np.asarray(vecs, dtype=np.float32)
        # L2-normalize so cosine distance == 1 - dot.
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = vecs / norms
        return [v.tobytes() for v in vecs]

    def embed(self, texts: list[str]) -> list[bytes]:
        if not texts:
            return []
        vecs = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False
        )
        return self._pack(vecs)

    def embed_one(self, text: str) -> bytes:
        return self.embed([text])[0]
