"""Integration test: index -> cluster -> search without loading real models."""

import numpy as np
import pathlib

from rqlex import config
from rqlex.db import Store
from rqlex import indexer, clusterer, semantic_search, tree
from rqlex.labeler import FakeLabeler


class StubEmbedder:
    """Deterministic embedder: one-hot vector from a stable hash of the text."""

    model_name = "stub"

    def embed_one(self, text: str) -> bytes:
        vec = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
        vec[hash(text) % config.EMBEDDING_DIM] = 1.0
        return vec.tobytes()


def test_index_cluster_search_pipeline(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("def main():\n    return 1\n")
    (src / "b.py").write_text("class Foo:\n    pass\n")
    (src / "note.txt").write_text("just some words here\n")

    embedder = StubEmbedder()
    stats = indexer.index_folder(str(src), embedder)
    assert stats["indexed"] == 3

    labeler = FakeLabeler()
    cstats = clusterer.run_clustering(str(src), labeler, threshold=0.5)
    assert cstats["clusters"] >= 1

    store = Store(src)
    try:
        roots = tree.load_tree(store)
        assert len(roots) >= 1

        results = semantic_search.semantic_search(
            str(src), embedder, "function definition", top_k=5, store=store
        )
        assert len(results) >= 1
        for path, score in results:
            assert 0.0 <= score <= 1.0
    finally:
        store.close()
