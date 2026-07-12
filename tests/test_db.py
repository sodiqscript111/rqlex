"""Unit tests for the SQLite storage layer (rqlex.db.Store)."""

import numpy as np
import pytest

from rqlex import config
from rqlex.db import IndexedFile, Store


def _upsert(store, filepath, content_hash, embedding, file_type="txt",
            size_bytes=1, last_modified=1.0, model="m"):
    return store.upsert_file(IndexedFile(
        filepath=filepath, content_hash=content_hash, file_type=file_type,
        size_bytes=size_bytes, last_modified=last_modified,
        embedding_model=model, embedding=embedding,
    ))


def _vec(seed: int) -> bytes:
    """Deterministic 384-dim vector with a couple of nonzero entries."""
    v = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
    v[seed % config.EMBEDDING_DIM] = 1.0
    v[(seed + 1) % config.EMBEDDING_DIM] = 0.25
    return v.tobytes()


def test_roundtrip_file_and_cache(tmp_path):
    store = Store(tmp_path)
    try:
        emb = _vec(1)
        fid = _upsert(store, "/a.txt", "hash1", emb, size_bytes=10,
                      model="stub-model")
        assert isinstance(fid, int)

        row = store.get_file_by_path("/a.txt")
        assert row is not None
        assert row["content_hash"] == "hash1"

        # Same content hash + model reuses the stored vector (cache key).
        cached = store.get_embedding_by_hash("hash1", "stub-model")
        assert cached == emb
        assert store.get_embedding_by_hash("nope", "stub-model") is None
    finally:
        store.close()


def test_read_helpers(tmp_path):
    store = Store(tmp_path)
    try:
        _upsert(store, "/a.txt", "h1", _vec(1))
        _upsert(store, "/b.txt", "h2", _vec(2))


        assert store.file_count() == 2
        assert store.cluster_count() == 0
        assert {r["id"] for r in store.all_files()} == {1, 2}
        assert store.file_path(1) == "/a.txt"
        assert store.file_path(999) is None
        embeddings = dict(store.file_embeddings())
        assert set(embeddings) == {1, 2}
    finally:
        store.close()


def test_search_returns_ranked_scores(tmp_path):
    store = Store(tmp_path)
    try:
        _upsert(store, "/a.txt", "h1", _vec(1))
        _upsert(store, "/b.txt", "h2", _vec(2))

        results = store.search(_vec(1), k=2)
        assert len(results) == 2
        for fid, score in results:
            assert 0.0 <= score <= 1.0
        # Closest vector first.
        assert results[0][0] == 1
    finally:
        store.close()
