"""Natural-language search.

Embeds the query with the same local model used during indexing, then ranks
stored file vectors by cosine similarity. Uses sqlite-vec KNN when available,
otherwise a Python cosine fallback (both live in Store.search).
"""

import logging
from pathlib import Path

from .db import Store

logger = logging.getLogger("reqlex")


def search(folder, embedder, query: str, top_k: int = 10, store=None) -> list[tuple[str, float]]:
    """Natural-language search. If `store` is provided it is used as-is (e.g. a
    read-only connection owned by the caller) and NOT closed here."""
    own_store = store is None
    store = store if own_store else store
    if own_store:
        store = Store(Path(folder))
    try:
        if store.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0:
            logger.warning("No indexed files. Run `reqlex index <folder>` first.")
            return []
        query_vec = embedder.embed_one(query)
        ranked = store.search(query_vec, top_k)
        paths = {
            r["id"]: r["filepath"]
            for r in store.conn.execute("SELECT id, filepath FROM files")
        }
        return [(paths.get(fid, "?"), float(score)) for fid, score in ranked]
    finally:
        if own_store:
            store.close()
