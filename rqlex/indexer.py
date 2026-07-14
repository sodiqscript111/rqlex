"""Indexing pipeline: walk -> extract -> cache-check -> embed -> store.

Two-level caching:
  1. mtime + size shortcut (Phase 2): if a recorded file has the same
     last_modified and size_bytes, skip it before even hashing.
  2. content_hash cache (Phase 1): the cache key is sha256(content) paired
     with the embedding model. If identical content was already embedded
     under the same model, reuse that vector -- so a renamed/moved file is
     never re-embedded, and a model change invalidates old vectors.
"""

import hashlib
import logging
import time
from pathlib import Path
from typing import Protocol

from . import extractor, walker
from .db import IndexedFile, Store

logger = logging.getLogger("reqlex")


class Embedder(Protocol):
    model_name: str

    def embed_one(self, text: str) -> bytes:
        ...


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index_folder(folder: str | Path, embedder: Embedder) -> dict:
    store = Store(Path(folder))
    seen: set[str] = set()
    stats = {"indexed": 0, "reused": 0, "skipped_unchanged": 0, "skipped_unsupported": 0}

    try:
        for path in walker.walk(folder):
            filepath = str(path)
            seen.add(filepath)
            st = path.stat()
            mtime = st.st_mtime
            size = st.st_size

            # Phase 2: mtime + size shortcut, before any hashing.
            existing = store.get_file_by_path(filepath)
            if (
                existing
                and abs(existing["last_modified"] - mtime) < 1e-6
                and existing["size_bytes"] == size
            ):
                stats["skipped_unchanged"] += 1
                continue

            text = extractor.extract(path)
            if text is None:
                stats["skipped_unsupported"] += 1
                continue

            content_hash = _sha256(text)

            # Phase 1: content-hash cache (paired with model).
            cached = store.get_embedding_by_hash(content_hash, embedder.model_name)
            if cached is not None:
                store.upsert_file(IndexedFile(
                    filepath=filepath, content_hash=content_hash,
                    file_type=extractor.file_type_of(path),
                    size_bytes=size, last_modified=mtime,
                    embedding_model=embedder.model_name, embedding=cached,
                ))
                stats["reused"] += 1
                continue

            embedding = embedder.embed_one(text)
            store.upsert_file(IndexedFile(
                filepath=filepath, content_hash=content_hash,
                file_type=extractor.file_type_of(path),
                size_bytes=size, last_modified=mtime,
                embedding_model=embedder.model_name, embedding=embedding,
            ))
            stats["indexed"] += 1
    finally:
        # Drop files that no longer exist on disk.
        for fp in store.all_filepaths():
            if fp not in seen:
                logger.info("Removing deleted file from index: %s", fp)
                store.delete_file(fp)
        store.commit()
        store.close()

    return stats
