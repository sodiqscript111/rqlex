"""Natural-language search.

Embeds the query with the same local model used during indexing, then ranks
stored file vectors by cosine similarity. Uses sqlite-vec KNN when available,
otherwise a Python cosine fallback (both live in Store.search).
"""

import logging
from pathlib import Path
from typing import Optional

from .db import Store
from .indexer import Embedder

logger = logging.getLogger("reqlex")


def semantic_search(
    folder: str | Path,
    embedder: Embedder,
    query: str,
    top_k: int = 10,
    store: Optional[Store] = None,
) -> list[tuple[str, float]]:
    """Natural-language search. If `store` is provided it is used as-is (e.g. a
    read-only connection owned by the caller) and NOT closed here."""
    own_store = store is None
    if own_store:
        store = Store(Path(folder))
    try:
        if store.file_count() == 0:
            logger.warning("No indexed files. Run `reqlex index <folder>` first.")
            return []
        query_vec = embedder.embed_one(query)
        ranked = store.search(query_vec, top_k)
        paths = {r["id"]: r["filepath"] for r in store.all_files()}
        return [(paths.get(fid, "?"), float(score)) for fid, score in ranked]
    finally:
        if own_store:
            store.close()
