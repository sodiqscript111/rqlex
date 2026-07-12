"""Unit tests for cluster-tree construction (rqlex.tree.load_tree)."""

import numpy as np

from rqlex import config
from rqlex.db import IndexedFile, Store
from rqlex import tree


def _upsert(store, filepath, content_hash, embedding):
    return store.upsert_file(IndexedFile(
        filepath=filepath, content_hash=content_hash, file_type="txt",
        size_bytes=1, last_modified=1.0, embedding_model="m", embedding=embedding,
    ))


def _vec(seed: int) -> bytes:
    v = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
    v[seed % config.EMBEDDING_DIM] = 1.0
    return v.tobytes()


def test_load_tree_nesting_and_files(tmp_path):
    store = Store(tmp_path)
    try:
        emb = _vec(1)
        a = _upsert(store, "/dir/a.py", "h1", emb)
        b = _upsert(store, "/dir/b.py", "h2", emb)
        store.clear_clusters()
        root_id = store.insert_cluster(None, "Code", None, [])
        child_id = store.insert_cluster(root_id, "Python", "*.py", [a, b])
        store.commit()

        roots = tree.load_tree(store)
        assert len(roots) == 1
        root = roots[0]
        assert root["label"] == "Code"
        assert len(root["children"]) == 1
        child = root["children"][0]
        assert child["label"] == "Python"
        assert child["file_pattern"] == "*.py"
        assert sorted(child["files"]) == ["/dir/a.py", "/dir/b.py"]
        assert child["parent"] == root_id
    finally:
        store.close()


def test_load_tree_relative_paths(tmp_path):
    store = Store(tmp_path)
    try:
        emb = _vec(1)
        fid = _upsert(store, "/base/x.txt", "h1", emb)
        store.clear_clusters()
        store.insert_cluster(None, "Docs", None, [fid])
        store.commit()
        roots = tree.load_tree(store, root=__import__("pathlib").Path("/base"))
        assert roots[0]["files"] == ["x.txt"]
    finally:
        store.close()
